<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/juno-logo-dark.svg">
    <img src="assets/juno-logo-light.svg" alt="Juno logo" width="96" height="96">
  </picture>
</p>

# Juno hardware validation kit

The kit runs Juno's correctness checks and performance readings on your machine and packs the results into
one zip file for you to send back. You start it with one command on Windows, Linux or macOS. It builds
Juno from the copy you downloaded, works out what your machine can run, lets you choose what to run, tells
you how long it will take, and shows progress while it runs. Nothing is uploaded: you decide whether to
send the zip.

## What you need

- **JDK 25 or later.** Check with `java -version`. Any vendor's build works; `JAVA_HOME` is used when set.
- **Maven 3.8 or later**, as `mvn` on `PATH` (`mvn.cmd` on Windows), or `MAVEN_HOME` set.
- **Network access** to Maven Central (for the build) and huggingface.co (for the models).
- **Disk:** 2 GiB free for the build, plus the models: 661 MiB for the `quick` suite and about 12 GiB for
  the others.
- **Memory:** most `quick` probes need 8 GiB of RAM, and one needs 10 GiB. The larger models' probes need
  12 to 20 GiB. A probe that does not fit is listed as not runnable, with the reason, and the others still run.
- **GPU (optional):** an NVIDIA GPU with its driver and the CUDA 12.x runtime on Linux, or an AMD GPU with
  ROCm 6 or later on Linux. On Windows and macOS the GPU probes are listed as not runnable: Juno's GPU
  backends do not run there yet. The CPU probes still run.

No administrator rights are needed, and nothing is installed outside the folder you download to, the local
Maven repository and the model cache.

## Get the code

Juno is developed in one workspace of side-by-side repositories:
 
| Repository | What it is |
|---|---|
| `juno` | the engine the kit builds and tests |
| `juno-test-kit` | this kit: everything we consider while testing Juno |
| `juno-cookbook` | showcases |
 
The kit is the only one you clone by hand. Its `workspace-checkout` script brings the rest.
 
Linux and macOS:
 
```bash
mkdir juno-ws && cd juno-ws
git clone https://github.com/ml-cab/juno-test-kit.git
cd juno-test-kit
export JUNO_GIT_BASE=https://github.com/ml-cab GIT_TERMINAL_PROMPT=0   # members using SSH: skip
./workspace-checkout.sh release-0.1.3
```
 
Windows (Command Prompt):
 
```bat
mkdir juno-ws && cd juno-ws
git clone https://github.com/ml-cab/juno-test-kit.git
cd juno-test-kit
set "JUNO_GIT_BASE=https://github.com/ml-cab"
set "GIT_TERMINAL_PROMPT=0"
workspace-checkout.bat release-0.1.3
```
 
In PowerShell, set the variables with `$env:JUNO_GIT_BASE="https://github.com/ml-cab"` and
`$env:GIT_TERMINAL_PROMPT="0"`, then run `.\workspace-checkout.bat release-0.1.2`.
 
- `release-0.1.3` is the project branch. Without a branch name, each repository goes to its
  default branch (currently same `release-0.1.3`).
- A branch that a repository does not have is created locally from its default branch, so check the
  script's log for that message.
- Without member access, the script reports `juno-planning`, `cab-web` and `links` as failed and exits
  with code 1. That is expected: go on to the run.
- For members, the script also links `CLAUDE.md`, `.claude/rules` and `.claude/skills` in the workspace
  root to `juno-planning`.
 
The suites, times and models in this README are those of `release-0.1.3`. On `release-0.1.2`, `quick`
downloads 637 MiB and takes 32 to 45 min, and `all` downloads about 12 GiB and takes 11.5 to 16.5 h.
 
If you were asked to test an exact Juno commit, check it out after the script, from `juno-test-kit`:
`git -C ../juno checkout <commit>`. Results are compared with a reference run at that commit.
 
Without git, download the Juno commit's archive from GitHub (the commit page, then "Browse files", then
"Code", then "Download ZIP"), unpack it beside `juno-test-kit` and rename the folder to `juno`, or set
`JUNO_ROOT` to the unpacked folder. The kit reads the commit from the unpacked folder's original name, so
with a renamed folder the commit is recorded as unknown; setting `JUNO_ROOT` keeps it.
 
The kit first installs Juno into your local Maven repository (`~/.m2`), then builds itself against it.
 
## Run it
 
Linux and macOS:
 
```bash
./juno-kit.sh
```
 
Windows (Command Prompt or PowerShell):
 
```bat
juno-kit.bat
```
 
With no options the kit asks what to run. To run the short suite without questions:
 
```bash
./juno-kit.sh --suite quick --yes
```
 
`quick` is not as quick as its name: allow 34 to 47 minutes on the reference machine. Leave the computer
and get some exercise once the measurements start.
 
For a full run, which tests all the supported model families:
 
```bash
./juno-kit.sh --suite all --yes
```
 
It needs about 22 GiB of models plus 2 GiB for the build, and takes 19 to 26 h on the reference machine.
Start it before a good night's sleep and expect it to continue into the next day.
 
To see what a suite would run, how long it would take and what it would download, without running,
downloading or building anything:
 
```bash
./juno-kit.sh --plan --suite all
```
 
`--plan` needs the kit built once. Run the kit once without `--plan` to build it, then stop it at the
confirmation prompt.

## Suites

| Suite | What it runs | Downloads | Time on the reference machine |
|---|---|---|---|
| `quick` | TinyLlama 1.1B: CPU checks and readings, plus the GPU ones where a GPU is usable; the all-MiniLM-L6-v2 embedding probe | 661 MiB | 34 to 47 min |
| `cpu` | every CPU probe on the kit's models, the three embedding models, the four Llama-3.2-1B block-format files and the nine Llama-3.2-1B IQ files (live checks) and `./juno quantize` from TinyLlama F16 to every format it writes (mean NLL of each output against the source) and TinyLlama in BF16 against F16 included | about 22 GiB | 16.5 to 23 h |
| `gpu` | every GPU probe on the text-generation models, the four Llama-3.2-1B block-format files and the Llama-3.2-1B IQ4_XS and IQ4_NL files and TinyLlama in BF16 against F16 included | about 18.5 GiB | 2.5 to 3.5 h |
| `all` | `cpu` and `gpu` together | about 22 GiB | 19 to 26 h |
| `custom` | the probes you name with `--probes` | the models they need | depends |

The reference machine is a 6-core, 12-thread workstation CPU from 2013 (no AVX2) with an 8 GiB NVIDIA GPU. Your times
will differ. Before it asks you to start, the kit runs a calibration of about a minute and scales the
estimate to your machine. The estimate does not include downloads, which the kit times separately.

If you have a fixed amount of time, `--budget 2h` (or `45m`, or `1h30m`) runs the most useful probes that
fit. A probe left out is listed with the reason.

## While it runs

The kit tells you at each stage whether you may use the computer:

1. **Build and downloads:** you may use the computer.
2. **Calibration and measurements:** leave it idle. The kit samples how much of the CPU, the GPU, GPU
   memory and RAM other programs use, and the report says it for each probe and for the whole run. It
   records amounts only, never which programs ran. A reading taken while the machine was busy, or one with
   no valid repetition, is re-run up to twice, then marked `NOISY`.

Also:

- Close games, 3D and video programs before the GPU probes.
- On a laptop, plug in. The kit warns when it runs on battery, because readings are slower and less steady
  and a long run can drain the battery.
- The kit warns when the connection is metered, and states the total download size.
- The kit keeps the machine from sleeping, without administrator rights: through the system's execution-state
  call on Windows, `caffeinate` on macOS, and `systemd-inhibit` on Linux where it is installed. When it cannot,
  it says so; then set your system not to sleep while the kit runs.

While probes run, the bottom of the window shows the probe running, whether you may use the computer, and a
progress bar for the whole run with the elapsed and remaining time. Each finished probe leaves one line:
`PASS` or `FAIL` for a check, `DONE` or `NOISY` for a reading, `ERROR` or `TIMEOUT` when it did not finish.
Colors are off when the output is not a terminal, when `NO_COLOR` is set, or with `--no-color`. The run
directory always gets a plain log, `kit.log`, with the same lines.

## If it stops

A failed, crashed or timed-out probe is recorded with its log, and the run goes on to the next probe. Your
results are useful whatever the probes found.

If the run itself is interrupted (you close the window, the machine restarts), continue it with:

```bash
./juno-kit.sh resume juno-kit-results/<run directory>
```

Probes that finished are not run again. To pack what an unfinished run has so far:

```bash
./juno-kit.sh pack juno-kit-results/<run directory>
```

If the build fails, the kit still writes a results zip with the build log and a description of the
machine. Please send that zip as well: a build failure on your system is a result.

## What to send back

At the end the kit prints the verdict, anything that needs attention, and the path of one file:

```
juno-kit-results/juno-kit-results-<os>-<architecture>-<cpu>[-<gpu>]-<UTC time>.zip
```

for example `juno-kit-results-linux-x86_64-intel-core-i7-8550u-geforce-mx150-20261204T213228Z.zip`. The
architecture is the instruction set: `x86_64` for every 64-bit Intel or AMD CPU (Java itself calls it
`amd64`, whoever made the CPU), `arm64` for Arm.

Send that file to the person who asked you to run the kit. It holds:

- a manifest: the kit version, the Juno commit, the kit's own SHA-256, the suites run and the hardware;
- one result file and one log per probe, and the unit-test reports;
- when a probe runs a local cluster, each node's error output, and the error file of any Java process
  that crashed, so a failure on your machine can be explained from the zip alone;
- `report.html`, a page you can open in any browser, and `SUMMARY.txt`, the same results as plain text.
  Both start with the verdict and what needs attention (a failed check, a reading re-run for noise, a run
  on battery, probes this machine could not run), then the machine, one line per probe, and the
  measurements as tables.

Read `report.html` or `SUMMARY.txt` first if you want to see what you are sending.

## Privacy

Before the zip is written, every file in it is scrubbed:

- your user name, your home directory, the machine's host name, and every IP and MAC address are replaced
  with placeholders, in the logs and the test reports too;
- a Java error file's list of environment variables is left out whole, since it can hold a password;
- hardware model names (CPU, GPU) are kept, because they are what the results are about;
- JFR recordings, which hold details of the machine, are never packed.

The kit's only network use is the Maven build and the model downloads. It uploads nothing.

## Models

The kit runs on its 23 models (five text-generation models, Llama-3.2-1B in the four 32-weight block formats and the
nine IQ formats, TinyLlama 1.1B Chat in F16 for the quantize and BF16 probes, the moondream2 vision model and three embedding
models), listed with their pins in
[`models.json`](src/main/resources/cab/ml/juno/kit/models.json) and fetched by Juno's model store
([Model Store](https://ml.cab/juno-documentation/model-store/)). Each supported model is one file in
a model repository; the default repository, `HF`, is the Hugging Face Hub (`https://huggingface.co`),
and every model is ungated and checked out of it at `<url>/<repo>/resolve/<commit>/<file>`. Each
download comes from that fixed commit, resumes if interrupted, and is checked against a pinned
SHA-256 before use. The default model is TinyLlama 1.1B Chat Q4_K_M. `./juno-kit.sh --list` shows
every model with its repository and download URL and marks the default.

| Model (id) | Size | Used by |
|---|---|---|
| TinyLlama 1.1B Chat, Q4_K_M (`tinyllama-1.1b`, default) | 637 MiB | every suite |
| Qwen2.5-3B Instruct, Q4_K_M (`qwen2.5-3b`) | 2.0 GiB | `cpu`, `gpu`, `all` |
| Phi-3.5-mini Instruct, Q4_K_M (`phi-3.5-mini`) | 2.2 GiB | `cpu`, `gpu`, `all` |
| Mistral 7B Instruct v0.1, Q4_K_M (`mistral-7b`) | 4.1 GiB | `cpu`, `gpu`, `all` |
| Qwen3-1.7B, Q4_K_M (`qwen3-1.7b`) | 1.0 GiB | `cpu`, `gpu`, `all` |
| moondream2, Q5_K (`moondream2`) | 1.8 GiB | `cpu`, `gpu`, `all` (image to text) |

Downloads go to Juno's model directory, `~/.cache/juno/models`, by default; change it with
`--cache-dir <dir>` or `JUNO_MODELS_DIR`. If you already
have some of these files, pass `--models-dir <dir>`. The kit uses a file there when its size and hash
match, and never writes to that folder. The cache directory's `verified.json` lists every supported
model with its repository, SHA-256 and download URL, and remembers the hash of each file it checked
by path, size and modification time, so a file is hashed once. The
[juno-cookbook](https://github.com/ml-cab/juno-cookbook) tests use the same directory and
`verified.json`, so a model downloaded by either serves both. The LoRA probes train their own small adapter during the run, so
no adapter is downloaded.

[`assets/complete-models.json`](assets/complete-models.json) lists every model the kit has ever
passed on, with each host and backend (CPU or GPU): a run in this checkout that passes on a model,
and `./juno-kit.sh ingest` of a run sent back, add the model and the host. A model passes on a
backend when every probe of that backend that used it ended PASS or DONE.

## Test images

The image-to-text probes send pictures kept in `fixtures/`.

- `family-breakfast.jpeg` (the `vision.content.moondream2` probe; scaled to 1200 pixels wide):
  "[Family Breakfast](https://stocksnap.io/photo/family-breakfast-LMR0DZI8W8)" by
  [Direct Media](https://stocksnap.io/author/145556) is marked with
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/?ref=openverse).

## Options

```
juno-kit.sh [options]            run probes (asks what to run when a console is attached)
juno-kit.sh resume <run dir>     continue an interrupted run
juno-kit.sh pack <run dir>       pack a run, finished or not, into the results zip

--suite quick|cpu|gpu|all|custom  what to run (quick: TinyLlama only)
--probes id,id,...                 run these probes (implies --suite custom)
--budget 45m|2h|1h30m              run the highest-priority probes that fit in this time
--yes                              no questions; --suite defaults to quick
--plan                             show what would run, the time, the downloads and the disk needed,
                                   and stop; writes, downloads and builds nothing
--list                             list the probes and models, with what this machine can run
--models-dir <dir>                 look for model files here first (never written)
--cache-dir <dir>                  where downloaded models go (default ~/.cache/juno/models,
                                   or JUNO_MODELS_DIR)
--out <dir>                        where results go (default juno-kit-results/)
--skip-build                       start the kit already built
--no-color                         no colors in the console (also when NO_COLOR is set)
-h, --help                         every option
```

On Windows, use `juno-kit.bat` in place of `./juno-kit.sh`; the options are the same.

## Common problems

| Message | What to do |
|---|---|
| "juno-kit needs JDK 25 or later" | install JDK 25 or later and put it first on `PATH`, or set `JAVA_HOME` to it |
| "juno-kit needs Maven 3.8 or later" | install Maven 3.8 or later and put `mvn` on `PATH`, or set `MAVEN_HOME` |
| "Not enough free disk to build" | free 2 GiB on the drive that holds the downloaded folder |
| "The downloads need N MiB" | free space, or pass `--cache-dir` on a drive with room for the models |
| a GPU probe "not runnable: CUDA: Juno found no usable NVIDIA GPU" | expected on Windows and macOS; on Linux, check that `nvidia-smi` works and that the CUDA 12.x runtime libraries are on the library path |
| "not runnable: 256-bit integer vectors" | expected on CPUs without 256-bit integer vectors (for example without AVX2); that probe needs them |
| "not runnable: memory: needs N GiB" | the machine has less RAM than that probe needs; the other probes still run |

## Exit codes

- `0`: the probes ran, whatever they found.
- `1`: the build failed (the zip still holds the build log), or the kit stopped on an unexpected error.
- `2`: a prerequisite is missing, there is not enough disk, or an option is wrong.
