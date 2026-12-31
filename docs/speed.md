# Glimmer 1.5 30B 성능 메모

이 문서는 `swik`의 Glimmer 1.5 30B 실행 성능을 어떻게 쟀는지 간단히 남긴다.

## 답변 쓰기

- GPU: Radeon RX 9070 XT 16GB (`gfx1201`), 빌린 PC. 메모리 클럭과 전력은 기록하지 않았다.
- OS: WSL2의 Linux
- 모델: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`
- 초안 모델: `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`
- greedy, 256토큰, `benchmarks/tokens/`의 프롬프트 언어마다 12개, 1회 측정
- 코드: [#22](https://github.com/SKY138m/swik/pull/22)의 마지막 성능 커밋

| | 초당 토큰 (12개 평균) | 가장 느린 것 | 가장 빠른 것 |
| --- | ---: | ---: | ---: |
| 코드 쓰기 | 172.79 | 144 | 212 |
| 영어 쓰기 | 142.07 | 123 | 159 |
| 한국어 쓰기 | 141.32 | 101 | 178 |

같은 코드의 다른 실행에서 코드 평균은 171.8~173.4였다. 프롬프트별 값과
768토큰 결과는 #22에 있다.

## 질문 읽기

RX 9070 16GB(메모리 2800MHz, 269W)에서 2,638토큰을 초안 모델 없이 3회 재서
2,150 tok/s였다. #22는 질문을 읽는 코드를 바꾸지 않았다.

## 이전 결과

RX 9070 16GB(메모리 2800MHz, 269W), 같은 모델과 초안 모델, greedy, 256토큰,
3회 측정에서는 코드 94, 영어 78, 한국어 55 tok/s였다. 그전 5회 측정에서는
코드 84.30, 영어 70.89, 한국어 49.38, 질문 읽기 2,152.82 tok/s였다. 카드가
달라 위의 표와 바로 비교할 수 없다.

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
