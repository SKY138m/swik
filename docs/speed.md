# Glimmer 1.5 30B 성능 메모

이 문서는 `swik`의 Glimmer 1.5 30B 실행 성능을 어떻게 쟀는지 간단히 남긴다.

## 측정 조건

- GPU: Radeon RX 9070 16GB (`gfx1201`), 메모리 2800MHz, 269W
- 모델: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`
- 초안 모델: `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`
- 쓰기: greedy, 256토큰. 아래 표의 값은 이 카드의 예상치
- 프롬프트 읽기: 2,638토큰, 초안 모델 끔, 3회 측정

## 결과

| | 초당 토큰 |
| --- | ---: |
| 코드 쓰기 (예상) | 173 |
| 영어 쓰기 (예상) | 142 |
| 한국어 쓰기 (예상) | 141 |
| 질문 읽기 | 2,150 |

쓰기 속도를 이 카드에서 마지막으로 잰 값은 같은 토큰 ID로 3회 측정한 코드 94,
영어 78, 한국어 55 tok/s다. 그 전 5회 측정에서는 코드 84.30, 영어 70.89, 한국어 49.38,
질문 읽기 2,152.82 tok/s였다.

## 재현

`benchmarks/bench_suite.py`가 같은 종류의 측정을 한다. 모델 경로는
`SWIK_MODEL`과 `SWIK_DRAFT`로 지정한다. 자세한 사용법은
[benchmarks/README.md](../benchmarks/README.md)에 있다.

```sh
export SWIK_MODEL=/path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
export SWIK_DRAFT=/path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
python3 benchmarks/bench_suite.py --out /tmp/bench.json
```

모델 가중치는 저장소에 포함되지 않는다. 모델 카드와 라이선스는
[THIRD_PARTY.md](../THIRD_PARTY.md)를 본다.
