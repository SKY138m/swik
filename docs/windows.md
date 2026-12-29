# Windows 지원 (실험적)

`swik`의 Windows 지원은 구현되어 있지만, 이 저장소에서는 Windows 실기에서
빌드·실행을 검증하지 않았다. Linux가 검증된 플랫폼이고 Windows는 실험적이다.
Windows에서 문제가 생기면 [이슈](https://github.com/SKY138m/swik/issues)로
알려 주세요.

## 요구 사항

- Windows 11 x64
- AMD HIP SDK 7.2 이상 (`gfx1200`/`gfx1201` RDNA4)
- Rust MSVC 툴체인 (`x86_64-pc-windows-msvc`)
- Visual Studio Build Tools

설치 방법은 AMD의 [HIP SDK for Windows](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/index.html)
문서를 본다. 지원 GPU 목록은 [시스템 요구 사항](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/reference/system-requirements.html)에
있다.

## 빌드

먼저 CPU 전용 빌드로 플랫폼 코드를 확인한다.

```powershell
cargo build --release --no-default-features
```

HIP 빌드는 HIP SDK의 `bin` 디렉터리를 `PATH`에 넣고 실행한다.

```powershell
$env:HIP_PATH = "C:\Program Files\AMD\ROCm\7.2"
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
cargo build --release
```

`build.rs`는 `HIPCC` 또는 `HIP_PATH\bin\hipcc.exe`/`hipcc.bat`을 찾는다.
`.bat`/`.cmd`는 `cmd /C call`로 실행한다. 오브젝트는 `.obj`, 아카이브는
`swik_hip.lib`이며, `llvm-ar`을 우선하고 없으면 `lib.exe`/`llvm-lib`을 쓴다.
링크는 `amdhip64.lib`만 하고 `HIP_PATH\lib`를 검색 경로에 넣는다. Windows에서는
`-fPIC`와 `stdc++`를 전달하지 않는다.

`lib.exe`는 Visual Studio Build Tools의 Developer Command Prompt/PowerShell에서
PATH에 있다. 일반 PowerShell에서는 `AR`에 `lib.exe`의 전체 경로를 지정하거나
`llvm-ar.exe`를 쓰면 된다.

## 실행

HIP SDK의 `amdhip64_*.dll`(예: `amdhip64_7.dll`)을 `target\release\swik.exe`
옆에 복사하거나 그 디렉터리를 `PATH` 앞에 둔다. Windows 로더는 실행 파일 옆
디렉터리, `System32`, 현재 디렉터리, `PATH` 순으로 찾는다. 드라이버가
`System32`에 다른 버전의 `amdhip64`를 둘 수 있으므로 SDK의 DLL을 실행 파일
옆에 두는 것을 권장한다.

```powershell
.\target\release\swik.exe `
  --model models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf `
  --draft models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf `
  --prompt "Write a snake game in Python."
```

## 구현 범위

- `src/platform.rs`: Windows용 메모리, OS 버전, 캐시 경로, 프로세스 RSS,
  `ReadFile`+`OVERLAPPED` 기반 `read_at`, `FILE_FLAG_NO_BUFFERING` direct I/O,
  CPU 토폴로지, affinity, 볼륨 정보, UTF-8 콘솔 초기화.
- `src/probe/**`: `/proc`·`/sys` 의존 코드를 Linux 전용으로 분리하고 Windows
  대체 구현을 추가했다. Windows CPU 사용량은 `GetSystemTimes`/`GetProcessTimes`로
  읽는다.
- `src/warehouse.rs`: `platform::read_at`/`open_direct`/`memory_info`를 사용한다.
  Linux PSI는 Windows에서 `None`이고, 가용 RAM 기준으로만 압박을 판단한다.
- `src/nano/**`: Windows CPU 토폴로지와 affinity를 `platform`으로 위임한다.
- `src/bin/nano_warehouse_check.rs`: RSS/메모리/직접 I/O를 플랫폼 helper로
  교체했다. `pressure` 모드는 Linux PSI/swap 전용이므로 Windows에서는 오류로
  중단한다. `stress`/`limits`/`hog`는 동작한다.
- `src/bin/nano_cpu_expert_check.rs`: 기본 모델 경로를 저장소 상대 경로로 두고
  `SWIK_MODEL`로 덮어쓸 수 있다.
- `README.md`, `README.ko.md`, 벤치마크 Python 스크립트의 Windows 경로.

## 알려진 제한

- Windows에는 Linux PSI, `/sys` PCIe 링크, KFD CU 수가 없다. 해당 값은
  `unknown`/`None`으로 두고, CU 수는 `gfx120`에서 `raw_cu * 2`로 추정한다.
  이 추정이 실제 CU 수와 맞는지는 Windows 실기에서 확인해야 한다.
- 64개를 넘는 논리 CPU에서는 단일 프로세서 그룹 fallback을 써서 토폴로지
  정확도가 떨어진다.
- `FILE_FLAG_NO_BUFFERING`의 오프셋·길이·버퍼 정렬은 4096바이트를 기준으로
  한다. 볼륨 섹터 크기가 다른 환경에서는 실기 확인이 필요하다.
- `std::env::args()`는 비-Unicode 명령줄 인자에서 panic할 수 있다.
- GGUF를 mmap한 동안 Windows에서는 파일을 삭제·이름 변경할 수 없다.
- `nano_warehouse_check --file`의 대상 경로 비교는 Windows에서 대소문자를
  구분한다.
- `nano_cpu_expert_bench`는 AVX2 커널을 고정하므로 AVX2가 없는 CPU에서는
  실행되지 않는다.
- Windows ARM64는 이번 범위가 아니다.

## 실기 검증 목록

1. `cargo build --release --no-default-features`와 CPU 단위 테스트
2. `cargo build --release`로 HIP 빌드
3. `swik --info`, `swik --tokenize-only`
4. `swik probe`, `swik budget`
5. GPU 추론 smoke test
6. `nano_warehouse_check stress`
7. Linux와의 출력·성능 비교

이 목록은 아직 Windows 실기에서 실행하지 않았다.
