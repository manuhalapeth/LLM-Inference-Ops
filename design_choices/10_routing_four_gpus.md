# Phase 10 design choices: four GPUs, and routing by cache

Phase 6 ran on two GPUs because no four GPU machine was available, and it left a question I wanted answered: at four servers, does sending a conversation back to the server that already holds its history beat simply sending each request to the least busy server? In November a four GPU machine came up, so this phase does both.

## 1. Rerunning one and two copies on the same machine

I could have taken Phase 6's one and two copy numbers and added a four copy run. But Phase 6 ran an older vLLM on a different machine, and its single copy happened to peak higher than this machine's does. Comparing across machines would have mixed up the hardware with the scaling. So the four GPU machine ran one, two and four copies with the same version, the same config and the same load per copy. The scaling curve is from one machine.

## 2. Scaling users with copies

Each step gives every copy the same number of users, from 64 to 512 per copy. That makes the per GPU curves directly comparable: if they lie on top of each other, the copies aren't getting in each other's way. They did, almost exactly, and the four copy machine made 3.99 times what one copy made.

## 3. Checking the front end had room

At four GPUs the gateway and NGINX carry about 130 requests and 31,000 streamed tokens a second. In Phase 4 one gateway process used most of a core at 6,000 tokens a second, so I doubled the gateway to 16 workers and the load generator to 16 processes, and I recorded each container's CPU during every step. At the peak the gateway used about six and a half cores and NGINX about two and a half, out of 184. That's what lets me say the scaling result belongs to the GPUs.

## 4. Adding vLLM's own router

NGINX only knows how to balance connections. vLLM publishes a router written in Rust with policies that route by cache: one keeps a tree of past prompts per server, and one reads which KV blocks each server actually holds, published by the servers themselves. I put it behind NGINX as a single upstream, so every routing run kept the same gateway, NGINX and four vLLM servers, and only the routing decision changed. The vLLM servers stayed up between routing runs, so no run got a warmer or colder cache than another.

## 5. Every setup pays for the router's needs

The KV aware policy needs every vLLM server to publish cache events and to expose an endpoint that turns a prompt into tokens. Rather than turn those on only for the router runs, every setup in this phase ran with them, the NGINX ones too. That way a difference between NGINX and the router can't come from one side doing extra work.

## 6. Conversations as the test load

Routing by cache only matters when requests share a prefix with earlier requests. The conversation load from Phase 6 does exactly that: each user opens a conversation about a long document and asks five follow ups, and every follow up repeats the whole conversation so far. I also split the latency by opening turn and follow up, because if cache affinity works, follow ups should get their first token much faster than openings.

## 7. Reading the router's own counters

The router keeps counters of what it decided and why. I scraped them at the end of every run instead of trusting the policy name on the run. That turned out to be the most important decision in the phase. The cache aware policy never had the tokens it needs to match prefixes, so every decision fell back to its load rule. The KV aware policy looked up every request and never found a cached block. The consistent hash policy hashed the request id, which is unique per request, so it was random. Without the counters, I would have written that cache aware routing doesn't help at four GPUs. What the data actually says is that it was never switched on.

## 8. Finding the same problem in my own stack

While checking why the hash policies didn't stick, I read what the gateway sends upstream. It forwards the request id and the run id, not the client's user id header. So the NGINX hash on the user id has been hashing an empty string, and NGINX falls back to round robin when the key is empty. That also means Phase 6's sticky routing run was round robin, which is why its numbers matched round robin almost exactly. I added a correction to the Phase 6 notebook and its design notes rather than leave a wrong conclusion standing.

## 9. Not fixing it in the write up

The fixes are small: forward the user id header from the gateway, and get the router's preparation step to accept requests. But the results were measured without them, and patching code after the fact would make the repository disagree with its own results. So the notebook reports what was measured, names the fixes, and leaves the cache affinity question open for a run where the counters show real matches before anything is measured.

## 10. The recommendation

One copy per GPU with NGINX least connections. It had the most tokens per second at every load, and its tail latency stayed under a second up to 1,024 users, while the setups that ignored load let one server pile up three to eight times the work of the quietest. It's also the simplest setup measured. Cache aware routing remains the right thing to try for long conversations, once it's verifiably doing what its name says.
