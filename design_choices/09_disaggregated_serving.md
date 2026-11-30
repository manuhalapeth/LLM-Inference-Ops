# Phase 9 design choices: disaggregated serving, second attempt

Phase 6 left one experiment unmeasured. Splitting a model into a prefill server and a decode server crashed vLLM 0.30.0 inside its scheduler, and I didn't debug it on paid time. In November I came back to it with a newer vLLM, a second way of moving the KV cache, and a load built for what disaggregation is supposed to fix.

## 1. Reading the code before renting a GPU

The crash was an assertion: a KV transfer finished for a request the scheduler no longer knew about. Before spending money I read the scheduler in 0.30.0 and 0.34.0 side by side. In 0.30.0 a request that finishes while its KV is still arriving (because the client hung up, or because it only wanted one token and the prefill server already made it) is freed immediately, and the transfer later reports an id that's gone. In 0.34.0 that request is held in a separate list until the transfer settles, and there's a test named after exactly this case. That gave me a hypothesis I could test, not just "upgrade and hope".

## 2. A test that tries to cause the crash

I wrote a small script that sends long prompts through the same prefill and decode setup in three parts: normal answers, one token answers, and clients that hang up a fraction of a second after sending. After each part it checks whether the decode server is still healthy. I ran it on both versions on the same machine, so the version is the only difference.

## 3. Being honest about what the test showed

The result was messier than the hypothesis. Version 0.30.0 crashed twice more with the same assertion, but both times on the very first request after startup, the readiness check. My targeted test, with dozens of clients hanging up mid transfer, didn't crash it. So I can say the crash is real, that 0.34.0 never showed it under any load, and which code path 0.34.0 changed. I can't say I isolated the exact trigger, and the notebook says so. The one strong clue was timing: 80 one token requests took 471 seconds on 0.30.0 and 22 on 0.34.0, and 480 seconds is the default time Mooncake waits before giving up on a transfer. That points at the same bookkeeping.

## 4. Rerunning the baseline on the new version

Everything else in this phase runs vLLM 0.34.0, so I didn't compare against Phase 6's numbers from 0.30.0. Two plain copies with least connections were rerun on the same machine, with the same loads, as the thing to beat. Every comparison in the notebook is inside one session on one machine.

## 5. A load that should favour disaggregation

The Phase 4 mix is a fair general test, but it isn't where splitting prefill and decode should shine. The case it's built for is long answers streaming while long documents arrive: on one server, a long prompt arriving can pause every stream on that server while it's processed. So I added an interference mode, half long answers and half long documents, and a new measure for it, the longest pause inside each answer. Average time between tokens hides a stall; the longest pause shows one.

## 6. Two ways to move the KV cache

Phase 6 used Mooncake. This time I added NIXL, the transfer library vLLM's own examples lead with, so a bad result couldn't be blamed on one connector. Both run behind vLLM's example proxies, and the proxy sits where the vLLM servers used to be, so the gateway, harnesses and dashboards didn't change.

## 7. Tuning Mooncake instead of dropping it

The first 0.34.0 run showed a new failure. Mooncake's TCP send queue filled within seconds, transfers failed, and failed transfers kept their KV blocks for eight minutes, so both servers filled up and stopped serving. I could have written Mooncake off, but the failure had clear knobs: a deeper queue, a 60 second abort timeout instead of 480, and recomputing a prompt instead of failing the request when a transfer fails. I kept the default run in the results as the cautionary tale and measured the tuned one next to it.

## 8. Finding out how the bytes actually moved

NIXL ran without errors but slowly, so I looked at the network sockets inside the decode container during a run. One TCP connection to the prefill server had carried 88.8 GB. UCX, the transport under NIXL, had fallen back to TCP, because these GPUs can't talk to each other directly and the containers couldn't share memory. I tried putting both servers in the host's process namespace so UCX could use shared memory; it moved data at the same rate, so I recorded that it didn't help rather than keep guessing on paid time.

## 9. Reading the decode speed fairly

NIXL's decode server streamed tokens faster than two copies did, which looks like disaggregation working. Before writing that down I checked how many requests it was running: never more than about 96, because the KV couldn't arrive faster. Two copies running a similar number of requests per GPU streamed just as fast. Most of the difference was batch size. And two copies never paused an answer for more than about 90 milliseconds at the 95th percentile at any load, because vLLM's chunked prefill already stops a long prompt from holding up the streams. I wrote the result that way, because the flattering reading wasn't the true one.

## 10. The recommendation

On two GPUs with no direct link between them, two copies won by about 60% on throughput, with identical answers. Disaggregation needs fast GPU to GPU transfer and enough GPUs to run one prefill server for several decode servers. This machine had neither, so I'd keep two copies here, and only revisit splitting on NVLink or RDMA hardware with four or more GPUs.
