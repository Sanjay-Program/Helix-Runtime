# Launch content drafts

These are drafts for maintainer use. Nothing here has been posted. Every post
must describe the same verified capabilities. Do not request stars, do not
claim production readiness, and do not post the same text to many communities
at once. Read each community's rules first.

## Shared verified facts

- BDNA is an experimental native C17 runtime for CPU neural-network and
  transformer inference.
- It has tensor and graph APIs, runtime SIMD dispatch (scalar, AVX2/FMA, NEON
  code), strict model loaders, and KV-cache decode.
- Two exact checkpoints are reference-verified: TinyStories byte-GPT (F32) and
  SmolLM-135M Llama (F32 and opt-in Q8).
- The default build passes 14 CTest entries on Linux with GCC 15.3.1; external
  fixture runs historically passed 16/16 with SmolLM weights.
- Measured TinyStories comparison: BDNA cached decode 2,291–3,306 steps/s and
  17.3–17.7 MiB peak RSS; one-thread CPU PyTorch 193–239 steps/s and
  277.8 MiB on the same host/session. PyTorch was faster at 64–255-byte
  prefill.
- Not production-ready. No GGUF, general model support, batching, serving,
  GPU, or training pipeline.

## Short announcement (repository/social)

> BDNA is an experimental native C17 runtime for CPU inference. It contains
> its own tensor engine, graph IR, SIMD dispatch, strict Safetensors/BDQ8
> loaders, and KV-cache transformer execution. Two small checkpoints are
> checked against pinned PyTorch/Transformers references. The point is
> readable, measurable systems code — with honest limits and raw benchmark
> data included. It is not a production engine.

## Hacker News (Show HN)

Title: `Show HN: BDNA – an experimental native C17 inference runtime`

Body:

> I built BDNA to understand and control the full small-model inference stack
> in readable C: tensors, a DAG graph IR, runtime AVX2/FMA and NEON dispatch,
> strict model loaders, and a KV-cache decode loop.
>
> What actually works: BDM1 F32 loading, a strict Safetensors F32 subset, a
> constrained config parser, BDQ8 v1 serialization, and reference-verified
> inference for two exact checkpoints — a 1M-parameter TinyStories byte-GPT
> and SmolLM-135M (F32 and opt-in row-wise Q8). The default CTest suite passes
> 14/14 in this checkout.
>
> What does not work: it is single-threaded, prefill is serial token-by-token,
> there is no GGUF, no general model support, no batching or serving layer, no
> GPU backend, and no production hardening. The Python package is a `ctypes`
> wrapper.
>
> On one measured TinyStories setup, cached decode was faster and process RSS
> was much lower than a one-thread CPU PyTorch reference path; PyTorch was
> faster for longer prompts. I have no fair comparison against llama.cpp, ONNX
> Runtime, or vLLM, so I am not claiming one.
>
> Repo: <link>. Feedback on what to harden next is welcome.

## Reddit — r/C_Programming

Title: `Experimental C17 inference runtime: tensors, graph IR, SIMD dispatch, Safetensors loader`

Body:

> I have been building BDNA as a C17 library for CPU neural-network inference.
> The parts I would value feedback on:
>
> - Tensor descriptors, byte strides, workspace/arena ownership
> - Kahn topological graph execution
> - Runtime CPUID/XCR0 dispatch with AVX2/FMA translation units isolated from
>   the generic build
> - Strict Safetensors/config parsing and a resolved versioned Q8 format
> - Portable scalar fallback design
>
> Verified scope is narrow: two exact checkpoints, F32 tiny byte-GPT and
> SmolLM-135M F32/Q8, tested against pinned references. Default tests pass.
> Large parts of the header are experimental helpers. I know about the open
> debt: global `-ffast-math`, incomplete sanitizer coverage, a GBDT OOB read
> report, serial prefill.
>
> Repo: <link>. If you see UB, ownership bugs, or portability mistakes in the C,
> I would like specific issue reports.

## Reddit — r/MachineLearning

Title: `[P] Experimental tiny C17 inference runtime with reference-verified TinyStories and SmolLM-135M paths`

Body:

> This is an engineering/measurement project, not a new model or a benchmark
> leaderboard entry. BDNA implements tensors, a graph IR, CPU kernels, strict
> model loaders, KV-cache decode, and Python `ctypes` bindings in C17.
>
> Evidence: two pinned checkpoints with external reference parity (TinyStories
> max absolute logit error 1.7e-5 and 38/38 greedy tokens; SmolLM F32 53/53
> top-1 with max absolute error 1.0e-4; Q8 48/53 top-1 and +7.36% prompt
> perplexity). Raw JSON results and scripts are in the repo.
>
> Limits: single-threaded, serial prefill, no GGUF, no general architecture
> support, no serving stack, no GPU. Q8 quality evidence is a small smoke set.
>
> Repo: <link>. I am especially interested in held-out Q8 quality evaluation
> and a clean batched-prefill parity design.

## LinkedIn

> I am sharing BDNA, an experimental native C17 inference runtime I maintain.
> It covers tensors, a graph IR, CPU SIMD dispatch, strict model loaders, and
> KV-cache transformer execution. Two small checkpoints are verified against
> pinned reference implementations, with raw benchmark data and known limits
> documented. It is not production software. I am looking for careful review
> on portability, memory safety, and reproducible benchmarking. Repository:
> <link>.

## X / Twitter thread

1. BDNA is an experimental C17 runtime for CPU neural-network inference.
   Tensors, graph IR, SIMD dispatch, strict model loaders, KV-cache decode.
   Not production-ready. <link>
2. Reference-verified paths: TinyStories byte-GPT (F32) and SmolLM-135M
   (F32/Q8). Default CTest 14/14 in this checkout. Raw results and scripts are
   in the repo.
3. Known limits: serial prefill, single-threaded model execution, no GGUF, no
   general model support, no serving/GPU. Looking for review and contributions.
4. Docs, audit, and release checklist are in the repository.

## Dev.to / Hashnode technical post

Title: `What I learned building a native C17 inference runtime with honest benchmarks`

Sections:

1. Why a native C runtime.
2. Tensor and memory ownership in C.
3. Graph IR and topological execution.
4. Runtime SIMD dispatch and why per-source AVX2 flags matter.
5. Strict model loading: config, Safetensors, BDQ8.
6. KV-cache prefill/decode and the serial prefill bottleneck.
7. Reference parity: how the TinyStories and SmolLM comparisons work.
8. Benchmarks: what the numbers mean and what they do not prove.
9. Known bugs, sanitizer gaps, and the roadmap.
10. How to build, test, and contribute.

## Systems/C communities

For lobste.rs or language-specific C communities, use the technical C focus
from the r/C_Programming draft. Link the audit and known issues; do not hide
the sanitizer gaps. Do not cross-post on the same day.

## Posting rules

- Post once per community. Read the rules first.
- Do not ask for stars or votes.
- Do not buy rankings or engagement.
- Do not claim a release exists until the release checklist passes.
- Correct mistakes publicly and update the repository.
