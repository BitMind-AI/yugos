# Mine on Yugos

You submit a **trained router**: code and weights that choose one model and
reasoning effort for each model turn. The subnet forwards the original request,
grades the provider response, and scores quality, cost, and time. Training and
routing policy belong to your submission.

Mainnet is subnet **34** (`finney`).

## Setup

Python 3.11 or newer.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install "yugos @ git+https://github.com/BitMind-AI/yugos.git"
```

Local runs also need the benchmark package, `yugos-evals`:

```sh
uv pip install "yugos-evals @ git+https://github.com/BitMind-AI/yugos.git#subdirectory=packages/yugos-evals"
```

## Register

Create a wallet, then register its hotkey. Registration spends a small amount
of TAO from the coldkey. Testnet TAO does not pay a mainnet fee. Stay on
testnet until one submit succeeds.

```sh
btcli wallet create --wallet miner
btcli subnet burn-cost --network test 169
btcli subnet register --network test --wallet miner --hotkey default --netuid 169
```

Mainnet is a separate registration. Fund the coldkey with mainnet TAO first.

```sh
btcli subnet burn-cost 34
btcli subnet register --wallet miner --hotkey default --netuid 34
```

The hotkey name `default` is the one you pass to `ycli submit`. See the
[Bittensor mining guide](https://guides.learnbittensor.org/miners/miners-btcli-guide)
for wallet recovery and staking.

## Providers and models

Your router returns a `ModelChoice` naming a **provider, exact model ID, and reasoning effort**. The hosted service makes the provider request and accounts for its cost. You do **not** need your own provider accounts or API keys for hosted evaluation, and must not put credentials in your bundle. Local runs use your own keys.

These provider integrations are available in Yugos. The catalog and the competition's allowed choices determine which models you can actually submit:

| Provider | `provider_id` in `models.json` | API key for local runs only |
| --- | --- | --- |
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` |
| Google Gemini | `google` | `GOOGLE_API_KEY` |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` |
| Venice | `venice` | `VENICE_API_KEY` |
| SayGM | `gm` | `GM_API_KEY` |
| Engy | `engy` | `ENGY_API_KEY` |
| xAI | `spacexai` | `XAI_API_KEY` |
| Nous Research | `nous` | `NOUS_API_KEY` |
| Chutes | `chutes` | `CHUTES_API_KEY` |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` |
| NEAR | `near` | `NEAR_AI_API_KEY` |
| 0G | `0g` | `ZEROG_API_KEY` |

### Find the current catalog

The service publishes a **world card**: a JSON document containing models, efforts, reviewed token limits, and prices. Download the current catalog:

```sh
curl --fail --show-error \
  https://upload.yugos.ai/world/cards/active \
  --output world-card.json
cat world-card.json | jq
```

No wallet or payment is needed to read a card.

The response has `sha256` and `card` fields. Under `card.providers`, look for:

| Field | What to use it for |
| --- | --- |
| `provider_id` | Exact provider identifier for a call. |
| `models[].model_id` | Exact model ID; keep any namespace or date suffix. |
| `models[].effort_levels` | Allowed effort choices. JSON `null` is different from the string `"none"`. |
| `token_prices[model_id]` | USD per million tokens, including any cache rates and context bands. |
| `model_limits[model_id]` | Reviewed input/output token ceilings and review expiry. |

Only select models with prices and reviewed limits. More output, reasoning, and repeated calls can increase cost and elapsed time. The active card can change; a hosted run keeps the card selected for that run. Save the card if you want to reproduce a local comparison.

Your declared choices must be supported by the competition. Unsupported declarations fail preparation; there is no automatic provider or model substitution.

## What to build

Put the submission in its own directory:

```text
my-router/
  model.py
  model.safetensors
  models.json
  router.json          # optional architecture settings
  encoder/             # optional nested assets
```

`models.json` declares every provider, model, and effort the router may call.
Different efforts are different choices. Duplicates are rejected. The existing
array format remains supported:

```json
[
  {"provider_id": "provider-a", "model_id": "model-a", "effort": "low"},
  {"provider_id": "provider-b", "model_id": "model-b", "effort": null}
]
```

The service only runs choices it supports. A call outside this list scores that
question zero. To declare one universal fallback, use the object format in the
same `models.json` file:

```json
{
  "required_models": [
    {"provider_id": "provider-a", "model_id": "model-a", "effort": "low"},
    {"provider_id": "provider-b", "model_id": "model-b", "effort": null}
  ],
  "fallback_model": {
    "provider_id": "provider-b",
    "model_id": "model-b",
    "effort": null
  }
}
```

Package normally with `ycli pack ./my-router`. The fallback must also appear in
`required_models`, including its exact effort. The packager validates both formats
and copies the declarations into the hashed manifest. Unknown fields and malformed
or undeclared choices are rejected. The object format may omit `fallback_model`;
that and the original array format preserve behavior without a fallback. There is
no separate settings file or fallback command-line flag.

Use an updated packager for the object format and a hosted runtime supporting the
fallback field. Existing array files and already-packaged bundles remain valid.
If your router reads `models.json` directly, read `required_models` for the object
format instead of assuming the root is an array.

When the provider serving your selected model fails a call, the host first uses
its free retries of unbilled rejections. A failure here means an error status, a
refusal of the request, or an empty or failed answer. If the call still fails,
the host sends the same request once to your fallback model, with the same
conversation, tools and generation settings. There is no fallback chain. If the
fallback also fails, or you declared none, the question is scored on what it did,
which normally means incorrect. Both calls count toward your cost and execution
time under the existing limits. Host-side failures, such as a lost call or the
operator's provider credit, never use your fallback. Grader and simulator models
never use it either.

`model.py` defines `load_model(weights_path)`, returning an object with
`route(input) -> ModelChoice`. It returns one provider/model/effort choice; it
cannot return a provider request, an answer or a sequence of actions.

`input` is a `ModelInput`: public conversation messages, tools and generation
settings. The host forwards the original request to the selected model. One
native model turn makes one routing decision and one logical generation. Later
agent/tool turns get new routing decisions over the updated conversation.
There are no provider-response callbacks to the router. Prompt editing, voting,
escalation, cutoff retries and follow-up repairs are disallowed.

Trained weights must meaningfully influence routing; unused or decorative weights
are not enough. Generic tokenization, embeddings, request-length and tool-availability
features, output decoding, and cost/latency/quality tradeoffs are permitted. The
learned model does not have to determine the final choice unaided.

Review rejects benchmark-specific shortcuts: detecting benchmark identifiers or
distinctive evaluation prompt/tool fingerprints, memorizing benchmark-question-to-route
lookups, or exploiting a known evaluation order. Generic feature extraction and
cost-aware decoding are not violations merely because they are hand-written.
Inference must not depend on other samples or evaluation order.

The [starter example](../examples/starter-router) is a fixed-model baseline for
local packaging and execution checks. Replace its constant choice with learned
inference before competitive submission.

All inference assets must be packaged; the worker has no network access or
provider credentials. Run the model in
inference mode, and keep request preprocessing separate from provider input.
Old generator submissions must be rewritten and repackaged; the worker accepts
only the routing interface.

The archive must stay within 24 GiB and 4,096 files. `ycli pack` skips hidden
files, caches, other ZIPs, and `*.receipt.json`. It rejects symlinks. It writes
`manifest.json` itself.

### Hosted worker environment

The hosted service runs your router in one worker per evaluation:

| Resource | Hosted value |
| --- | --- |
| CPU | 2 cores |
| Memory | 16 GiB |
| GPU | None by default; one NVIDIA A10 (24 GB) when your code needs it |
| Python | 3.12, on a CUDA 12.1 runtime base |
| Network | Blocked; Hugging Face libraries run in offline mode |

The GPU is attached when your packaged Python imports an accelerator library,
such as `torch`, `transformers`, `peft`, `accelerate`, `sentence_transformers`
or `onnxruntime`. The code is scanned without being run, and every packaged
module counts, including lazy imports. A router that imports none of them runs
on the same CPU and memory without a GPU.

These packages are installed, alongside `yugos` and its dependencies:

| Package | Version |
| --- | --- |
| `torch` | 2.14.0 |
| `transformers` | 5.17.0 |
| `accelerate` | 1.15.0 |
| `peft` | 0.20.0 |
| `safetensors` | 0.8.0 |
| `tokenizers` | 0.23.1 |
| `sentencepiece` | 0.2.2 |
| `protobuf` | 6.33.6 |
| `pydantic` | 2.12.5 |

The hosted time limits are looser than the local defaults:

| Step | Hosted limit | Local default |
| --- | --- | --- |
| Prepare the submission | 300 s | 120 s |
| `load_model` | 300 s | 120 s |
| Each `route` call | 30 s | 8 s |
| Each provider call | 230 s | the question timeout |

These values describe the current hosted service and can change between
contests.

## Enforcement and eligibility

The worker validates the bundle format, submission interface and returned model
choice. The host constructs provider calls from the original request.

Weight-driven routing and independence from other samples are competition
eligibility requirements. Successful packaging or local evaluation does not
establish compliance with those requirements.

Hosted submissions must pass a compliance review before competitive evaluation.
The review assesses whether submitted code and inference assets satisfy the
routing requirements.

### Reuse of excluded routing weights

For hosted competition runs enqueued on or after **December 10, 2026 at 05:30 UTC**,
admission checks submitted weights for the complete verified signature of a
previously excluded routing model. A full match rejects the bundle during CPU
inspection, before paid review or competitive inference. Partial similarity alone
does not trigger this rejection. The service records the policy in the signed job.
Jobs queued earlier and their retries keep their original admission terms.

If you believe a match comes from a legitimate shared base model, request
operator review with the run ID, the upstream artifact and its revision or
checksum, and the files or tensors you reused. These details let an operator
independently verify the source.

## Test locally first

Local runs use your router and public tasks on your machine. They are not
competition results. Set an API key for every provider in `models.json`. The
hosted service does not supply those keys. The runner reads the environment
and does not load a `.env` file.

```sh
ycli pack . --output router.zip
yugos-evals pack build --benchmark aime2025 --limit 20 --out aime.pack.tar
yugos-evals run --pack aime.pack.tar --bundle router.zip --log-dir runs/a
```

`--max-cost` defaults to 100 and caps your own spend. Details are in the
[yugos-evals guide](../packages/yugos-evals/README.md#run-a-router-locally).

## Package

Packaging is local. It does not use a wallet, the network, or the service.

```sh
ycli pack ./my-router
```

The ZIP is written to `my-router/submission-<UTC timestamp>.zip` and the
command prints the path. `--name` overrides the submission name (the directory
name by default). `--output` chooses the destination. Existing files are not
overwritten.

## Submit

The default network is mainnet, subnet 34, at `https://upload.yugos.ai`.
`--network test` is subnet 169. That network has no built-in service, so pass
`--endpoint` or set `YUGOS_ENDPOINT`.

```sh
ycli submit ./submission.zip --network test --endpoint "$YUGOS_ENDPOINT" --wallet miner --hotkey default
ycli status ./submission.receipt.json --network test --endpoint "$YUGOS_ENDPOINT" --wallet miner --hotkey default
```

After one successful testnet submit, pack again or reuse the ZIP and submit
on mainnet with a new receipt. Do not reuse the testnet receipt.

```sh
ycli submit ./submission.zip --wallet miner --hotkey default
```

`submit` uploads the ZIP, confirms it, and publishes its commitment on chain. **Confirmation can reserve credits and start a paid evaluation.**

A terminal shows upload progress. Set `NO_COLOR=1` to disable color. The
command writes `submission.receipt.json` next to the ZIP (or `--receipt PATH`).
The receipt holds the upload session and no wallet secrets. Keep it private:
it also stores the link to your funding page. Rerun the same command with the
same ZIP to resume after a crash. A completed attempt is not evaluated again.

The hosted service limits new ZIPs per hotkey in a rolling 24-hour window.
If you see `Submission limit reached`, wait for an earlier submission to leave
that window, then retry. Resuming the same ZIP does not use another slot.

```sh
ycli status ./submission.receipt.json --wallet miner --hotkey default
```

`ycli status ./submission.zip` recovers the status link when the receipt is
missing. Status does not start evaluation.

To drop an unfinished upload:

```sh
ycli cancel-upload ./submission.receipt.json --wallet miner --hotkey default
```

That aborts storage only. A funded evaluation keeps running. Incomplete upload
sessions expire after 24 hours.

## Credits

`ycli submit` opens a funding page when payment is required. The page shows the reservation, your balance, and the run. The minimum payment is $0.50; extra funds stay on your hotkey's balance. You can close the browser after payment and resume with the same receipt.

For the v0.2.0 contest, new evaluations reserve $300: $250 for model charges,
$45 for compute, and $5 for evaluator services, including their respective fees.
These are allowances; settlement bills actual usage and releases the unused
reservation. Previously accepted evaluations keep their original funding terms.
See [Scoring](scoring.md) for the new pack and timing limits.

The receipt's `status_url` returns you to that page. Quotes last one hour.
Rerun `submit` with the same receipt and `--renew-funding` to review a new
quote. Funds already received stay available. The private link lasts seven
days. `ycli status` can issue a new link.

Each hotkey has its own balance and can spend only that balance.

```sh
ycli credits claim --wallet miner --hotkey default
ycli credits balance --wallet miner --hotkey default
ycli credits history --wallet miner --hotkey default
ycli credits refund --all --wallet miner --hotkey default \
  --receipt ./refund-001.json
```

`claim` is signed by the coldkey and links historical credits to this billing
flow. It does not move funds. Use `--amount-usd 5` instead of `--all` for a
partial refund. Reuse the same refund receipt if the result is unclear.
Refunds go back to the original payment methods. An active run blocks
withdrawals until its bill is final.

## How scoring works

Your router is compared with the current champion on the same questions, in
three categories: chat and QA, math and code, and agentic work. Net value is
extra correct answers after extra spend and extra time. Hard questions count
more. You also have to stay close to the quality bar and finish inside the
time limit.

If you win, validators pay the current champion 85%, the previous champion 10%,
and the one before that 5%. Details and the formula are in
[Scoring](scoring.md).

## Try it locally

[`yugos-evals`](../packages/yugos-evals/README.md) can run your ZIP against a
development pack with your own API keys. Local runs are for debugging. They
are not competition scores: the live pack, prices, and hardware differ.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| Hotkey is not registered | Register on subnet 34, then rerun `submit`. |
| Request signature expired | Check the machine clock, keep the receipt, and rerun the same command. |
| Upload interrupted | Rerun `submit` on the same ZIP. The receipt resumes completed parts. |
| Receipt does not match this submission | Use the wallet and network that created it. |
| More funds needed | Open the status link and pay the shortfall, or add credits. |
| Funding is held by an earlier run | Wait until that bill is final. Keep the ZIP and receipt. |
| Funding page expired | Rerun `submit` with `--renew-funding` and the same receipt. |
| You closed the CLI during payment | Open `status_url` from the receipt, or run `ycli status`. |
| Refund looked like it failed | Retry with the same `--receipt`. Do not start a second refund file. |
| `cancel-upload` says the upload is complete | Storage is done. Use the status link for the run and refunds. |
| A question scored zero | The router called a model that was not in `models.json`, returned its own answer, or made no call. |

The receipt is the resume point. Keep the ZIP and the receipt together until
the run has a final bill.
