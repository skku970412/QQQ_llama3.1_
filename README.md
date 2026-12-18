# QQQ · Llama 3.1 양자화 실험

[QQQ](https://github.com/HandH1998/QQQ)의 양자화 흐름을 Llama 3.1에 적용하며 정리한 실험 코드입니다. 모델 로딩부터 회전 변환, 스무딩, GPTQ, 양자화 모델 평가까지의 연결을 살펴볼 수 있습니다.

## 1. 모델 변환 순서

[양자화 스크립트](examples/quant_model.py)는 토크나이저와 모델을 불러온 다음 선택한 회전·스무딩 변환을 적용하고, 보정 데이터로 GPTQ를 실행합니다. 기본값은 회전 활성화와 스무딩 비활성화입니다.

| 작업 | 시작할 파일 |
| --- | --- |
| 모델과 토크나이저 선택, 보정 데이터 설정 | [quant_model.py](examples/quant_model.py) |
| Llama 레이어 변환과 가중치 양자화 | [스무딩 모듈](QQQ/smooth/models/llama.py) · [GPTQ 모듈](QQQ/gptq/models/llama.py) |
| 양자화 체크포인트에서 텍스트 생성 | [test_model.py](examples/test_model.py) |
| Perplexity와 태스크별 평가 | [eval_model.py](examples/eval_model.py) |

## 2. Python과 CUDA 환경 확인

PyTorch, Transformers, Datasets와 CUDA 확장 모듈의 호환성을 먼저 확인합니다. 저장소에 포함된 `.so`는 특정 Python과 Linux 환경용입니다. 환경이 다르면 원 프로젝트의 빌드 절차에 따라 확장 모듈을 준비하세요.

의존성 준비 후 루트에서 아래 명령으로 각 스크립트가 받는 인자를 확인합니다.

```sh
python -m examples.quant_model --help
python -m examples.test_model --help
python -m examples.eval_model --help
```

## 3. 체크포인트 생성과 확인

`models/llama-3.1`에 사용 권한이 있는 원본 모델과 토크나이저를 준비한 경우의 예시입니다. 실제 경로와 보정 데이터 구성을 먼저 확인하세요.

```sh
python -m examples.quant_model --model_path models/llama-3.1 --save_path results
python -m examples.test_model --model_path results/llama-3.1 --tokenizer_path results/llama-3.1 --prompt "The capital of France is"
```

`--tokenizer_path`를 생략한 양자화 실행에서는 모델 경로를 토크나이저 경로로 사용합니다. 저장 단계에서 `--save_path` 아래에 입력 모델의 마지막 디렉터리명이 붙으므로 평가 단계에서는 그 하위 경로까지 지정합니다.

## 4. 비교 기준

먼저 짧은 프롬프트로 모델과 토크나이저가 함께 로드되는지 확인합니다. 이후 [평가 코드](examples/eval_model.py)의 `--eval_ppl`과 `--tasks`로 지표를 분리해 기록하세요. 원본과 양자화 모델을 비교할 때는 데이터, 문맥 길이, 배치 크기를 같게 유지합니다. 이 저장소에서는 검증된 속도 향상 수치를 제시하지 않습니다.
