# Glimmer 1.5 30B 성능 메모

이 문서는 `swik`의 Glimmer 1.5 30B 실행 성능을 어떻게 쟀는지 간단히 남긴다.

## 측정 조건

- GPU: Radeon RX 9070 16GB (`gfx1201`), 메모리 2800MHz, 269W
- 모델: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`
- 초안 모델: `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`
- greedy, 256토큰, 같은 토큰 ID, 3회 측정
- 프롬프트 읽기: 2,638토큰, 초안 모델 끔

## 결과

| | 초당 토큰 |
| --- | ---: |
| 코드 쓰기 | 94 |
| 영어 쓰기 | 78 |
| 한국어 쓰기 | 55 |
| 질문 읽기 | 2,150 |

같은 조건의 이전 5회 측정에서는 코드 84.30, 영어 70.89, 한국어 49.38,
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
