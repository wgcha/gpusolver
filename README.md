# gpusolver

NVIDIA Warp 기반 구조 FEM 솔버 (Windows 네이티브 GPU). 소재 물성시험(준정적 인장/압축, SHPB·고속인장)
해석과 재료 계수 gradient 기반 역공학이 목적. 설계는 [docs/design.md](docs/design.md).

## 폴더
| 경로 | 내용 | 라이선스 |
|---|---|---|
| `src/gpusolver/` | 자체 Warp 솔버 | 자체 코드 |
| `ported_jaxfem/` | JAX-FEM 차용·포팅 코드, 검증 레퍼런스 | GPL-3.0 |
| `examples/` | 최소 예제와 JAX-FEM 비교 | 자체 코드 |
| `tests/` | 접선·adjoint 유한차분 검증, k 파일 리더 | 자체 코드 |

## 실행 (Windows)
```powershell
py -3.12 -m venv .venv; .venv\Scripts\python -m pip install -e . pytest
.venv\Scripts\python -m pytest -q tests
cd examples; ..\.venv\Scripts\python 01_linear_static.py; ..\.venv\Scripts\python 02_hyperelastic_static.py; ..\.venv\Scripts\python 03_j2_plasticity_cyclic.py
```
LS-DYNA 메쉬로 인장 해석 (노드셋 1 고정, 2 인장):
```powershell
cd examples; ..\.venv\Scripts\python 04_kfile_tension.py model.k --fix-set 1 --pull-set 2 --dir 2 --delta 0.5 --steps 20
```
JAX-FEM 레퍼런스 (WSL) 후 비교:
```powershell
wsl -d Ubuntu -- bash -lc "source ~/miniforge3/etc/profile.d/conda.sh && conda activate jax-fem-env && cd /mnt/e/gpu_solver/gpusolver && python ported_jaxfem/reference/jaxfem_reference.py"
cd examples; ..\.venv\Scripts\python compare_jaxfem.py
```
