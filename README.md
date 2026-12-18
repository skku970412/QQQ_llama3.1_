# QQQ · Llama 3.1 양자화 실험

[QQQ](https://github.com/HandH1998/QQQ)의 양자화 흐름을 Llama 3.1에 적용하며 정리한 실험 코드입니다. 모델 로딩부터 회전 변환, 스무딩, GPTQ, 양자화 모델 평가까지의 연결을 살펴볼 수 있습니다.

| 작업 | 시작할 파일 |
| --- | --- |
| 모델과 토크나이저 선택, 보정 데이터 설정 | [quant_model.py](examples/quant_model.py) |
| Llama 레이어 변환과 가중치 양자화 | [스무딩 모듈](QQQ/smooth/models/llama.py) · [GPTQ 모듈](QQQ/gptq/models/llama.py) |
| 양자화 체크포인트에서 텍스트 생성 | [test_model.py](examples/test_model.py) |
| Perplexity와 태스크별 평가 | [eval_model.py](examples/eval_model.py) |

## 실행 환경

PyTorch, Transformers, Datasets와 CUDA 확장 모듈의 호환성을 먼저 확인합니다. 저장소에 포함된 `.so`는 특정 Python과 Linux 환경용입니다. 환경이 다르면 원 프로젝트의 빌드 절차에 따라 확장 모듈을 준비하세요.

의존성 준비 후 루트에서 아래 명령으로 각 스크립트가 받는 인자를 확인합니다.

```sh
python -m examples.quant_model --help
python -m examples.test_model --help
python -m examples.eval_model --help
```

양자화 단계에서 `--model_path`와 `--tokenizer_path`를 지정하고 `--save_path`로 별도 출력 위치를 선택합니다. 원본과 결과를 비교할 때는 같은 데이터와 문맥 길이를 사용하세요.
