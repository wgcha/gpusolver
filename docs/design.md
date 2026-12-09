# gpusolver 설계안 (v0, 2026-12-09)

## 1. 목표와 범위
- 소재 물성시험 해석: 준정적 인장/압축, 충격(SHPB, 고속인장).
- 재료모델 계수 역공학: 실험 하중-변위(또는 DIC 변형률) 이력과의 오차를 gradient 기반 최적화.
- 필요 기능: Newton-Raphson 정적, dynamic implicit (Newmark/HHT-α), smooth damage로 파손 순간까지
  (파손 후 강성≈0, 균열 진전 불필요), 재료 계수에 대한 gradient.
- 플랫폼: Windows 네이티브, NVIDIA Warp ≥1.5 (현재 1.20), GTX 1650 Ti 4 GB. JAX-FEM(WSL)은 검증 레퍼런스.

## 2. 폴더 구조와 라이선스 경계
```
src/gpusolver/        자체 코드 (Warp). ported_jaxfem 를 import 하지 않는다.
  mesh.py             HEX8 메쉬, Gauss 적분, dN/dX·JxW 사전계산 (NumPy)
  materials.py        재료 wp.func: stress(F,p), dstress(F,dF,p)
  fem.py              커널 팩토리, BSR 조립, Dirichlet, Newton, adjoint
ported_jaxfem/        JAX-FEM 유래 코드 (GPL-3.0). 파일별 SPDX/출처 표기. 지우면 GPL 코드 없음.
  reference/          WSL에서 돌리는 레퍼런스 해석
examples/, tests/     예제, FD 검증
```

## 3. 핵심 설계 (현재 구현)
- **정밀도**: 전부 float64 (`wp.vec3d`, `wp.mat33d`). 1650 Ti의 FP64는 FP32의 1/32이지만 implicit Newton/Krylov 정확도가 우선. 성능 단계에서 혼합정밀도 검토.
- **정식화**: total Lagrangian, HEX8 2×2×2 Gauss. (e,q) 스레드당 F 계산 → P, 접선 계산 → atomic 조립.
- **재료 인터페이스**: `stress(F,p)`와 방향미분 `dstress(F,dF,p)` 두 함수만 구현하면 커널 팩토리가 내력·접선 커널을 생성. 4차 텐서를 저장하지 않고 K_ab = Σ dP[e_k⊗∇N_b]·∇N_a 로 열 단위 조립.
- **희소행렬**: 3×3 블록 BSR (`warp.sparse`). 희소 패턴과 (요소, a, b)→블록 인덱스 맵은 NumPy로 1회 생성.
- **Dirichlet**: 자유도 마스크로 행·열 제거, 대각 1. 하중증분 시작마다 일관 예측자 du_f = −K_ff⁻¹K_fc Δu_c 로 경계층 요소 과변형 방지.
- **선형 솔버**: Warp CG + Jacobi(블록 대각) (GPU), 소규모/검증용 SciPy direct.
- **Gradient (adjoint)**: 평형 r_f(u,θ)=0 에서 목적 L(u, f_c, θ). 반력 R=cᵀf_int 의 경우
  dR/dθ = (c − λ)ᵀ ∂f_int/∂θ,  K_ff λ_f = K_fc c.
  vᵀ∂f/∂θ 는 내력 커널을 `wp.Tape`로 역전파해 얻는다 (재료 함수가 p 배열을 직접 읽으므로 자동으로 p.grad 누적). 접선 대칭 가정; 비대칭 모델은 Kᵀ 해석으로 확장.

## 4. 검증 결과 (현재)
막대 1×1×3, HEX8 6×6×18 (931 노드), 아래면 고정, 윗면 u_z=δ.

| 케이스 | Warp vs JAX-FEM 변위 최대 상대오차 | 반력 상대오차 |
|---|---|---|
| 선형탄성 E=70e3, ν=0.3, δ=0.003 | 2.9e-13 | 4.4e-14 |
| Neo-Hookean E=1e3, ν=0.3, δ=0.6 (20 %), 4증분 | 4.9e-11 | 1.3e-9 (JAX-FEM 수렴 허용오차 수준) |

- Newton 증분당 2회, 2차 수렴 (4.7e-2 → 3.8e-5 → 3.0e-11).
- 접선 vs 내력 중앙차분: 상대오차 < 1e-7 (선형, NH).
- 반력의 dF/dE, dF/dν adjoint vs 유한차분: 상대오차 < 1e-5 (CG, direct 모두).

## 5. 로드맵
1. **(완료) 정적 선형/초탄성 + 반력 gradient.**
2. **경로의존 재료**: (e,q)별 상태변수 배열(소성변형, 등가소성변형률, 손상). J2 return mapping(유한변형은 곱분해 또는 로그변형률), 변형률속도 의존(Johnson-Cook, Cowper-Symonds) — SHPB용. 국소 return mapping의 일관 접선은 `dstress`에 해당하는 국소 선형화로, 국소 VJP는 Warp Tape로.
3. **Dynamic implicit**: Newmark-β / HHT-α. 유효 접선 K + M/(βΔt²) (+감쇠). 질량행렬은 같은 BSR 패턴 재사용. SHPB 시편은 바(bar)를 직접 모델링하지 않고 입·출력봉 계면 변위/하중 이력을 경계조건으로 주는 방식 우선.
4. **Smooth damage**: P = g(D)·P_eff, g = (1−D)+η (η≈1e-6 잔류강성), D = 1−exp(−⟨(κ−κ₀)/κ_c⟩^m) 같은 매끄러운 함수로 gradient 연속성 확보. 파손 판정은 D→1 도달 시점, 이후 해석 중단. 연화로 인한 메쉬 의존성은 점성 정규화(D 진전 지연) 또는 요소크기 스케일링으로 완화.
5. **시간이력 adjoint**: 이산 adjoint를 시간 역방향 스윕으로. 각 증분의 상태(u, 상태변수)를 저장(4 GB 제약 시 checkpointing). 목적 L = Σ_t (F_sim − F_exp)² (+ DIC 변형률장). 최적화는 SciPy L-BFGS-B(계수 상·하한).
6. **성능**: Newton 루프의 host 전송 제거, CUDA graph 캡처, 선형솔버 개선(블록 Jacobi→AMG: AmgX 또는 pyamg CPU 비교), FP32 조립+FP64 Krylov 혼합정밀도 검토.
7. **메쉬 I/O·요소**: meshio로 Abaqus inp / gmsh 입력, 결과 VTU 출력. 필요 시 TET10, 저감적분/F-bar(비압축 소성 잠김 방지).

## 6. 미결 사항 (사용자 확인 필요)
- 1순위 재료모델 (예: J2 + Johnson-Cook + 손상) 과 실험 데이터 형식.
- 시편 형상·메쉬 원천 (Abaqus inp 재사용 여부).
- 자체 코드(`src/gpusolver`) 라이선스 표기 방식.
