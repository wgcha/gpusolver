# ported_jaxfem/ — JAX-FEM 유래 코드 (GPL-3.0)

이 폴더의 코드는 [JAX-FEM](https://github.com/deepmodeling/jax-fem) (commit `ed15498`, GPL-3.0-or-later)
을 차용·포팅한 것이다. 사내 전용 사용 전제로 들여왔으며, 외부 배포 시 GPL-3.0 의무가 따른다.

규칙
- 각 파일 머리에 `SPDX-License-Identifier: GPL-3.0-or-later` 와 원본 경로를 적는다.
- `src/gpusolver/` (자체 코드)는 이 폴더를 import 하지 않는다. 이 폴더만 지우면 GPL 코드가 사라지도록 유지한다.
- 포팅한 알고리즘을 자체 구현으로 교체하면 여기서 삭제한다.

현재 내용
- `reference/jaxfem_reference.py` : 검증용 JAX-FEM 레퍼런스 해석 (WSL `jax-fem-env`에서 실행).
  원본 `tests/benchmarks/hyperelasticity/test_hyper_elasticity.py`의 문제 정의를 차용.
