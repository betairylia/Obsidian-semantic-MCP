---
categories:
  - "[[Articles]]"
author:
  - "[[Irylia]]"
created: 2026-02-27
project: "[[Melode]]"
---
# Overview
[[关于记忆 202602270512]]

I want a system that auto-connects concepts, implemented for enhancing agent memory.
**The core concept** is it will work on massive amount of raw text data, split them into manageable chunks, and learn the relationship between them. **Usage**: this tool will be exposed as a MCP server, and will be configured via auto-injection. Ideally, upon receiving user prompt, the system will automatically find related nodes in the graph and recommend to the LLM by appending a list after the user prompt. Items in the list should kept short, encouraging the LLM to pick an entry and view it, which provides richer context and also is the training signal for the system. The LLM is also capable to traverse across the graph by *semantic search* (with a prompt) and *walk on the graph* - the system automatically appends a related list (the same one as appended to prompts), advertising linked nodes upon the LLM opened one node to check its details. Each query to the system will then produce a chain of navigations, an arbitrary sequence of *traverse*s and *jump*s (semantic search), which can then be used to alter the connecting weights on the nodes along the chain, hence learning.
The agent can also add notes into the system. Ideally, every conversation between the agent and the user (or other agents, or the agent themselves) will be stored directly into the system, allowing raw-text level memories.
The recommendation system contains two channels: "fresh" and "persistent". "fresh" should be aware of current time, where newly added notes/conversations get higher weights, and learned connection weights decay through time, make recently-queried chains more important. "persistent" is persistent, and focus on more of a long-term memory rather than recent working context, so should not be time-dependent. Rather, a positive training signal will supress other connected (but not activated) weights.

## Manageable chunks and context length
Many notes in the system will be very long. To process them efficiently, we should consider *chunking*.
When any note gets added into the system, the system divides the raw text into `chunks` that are no larger than a configurable threshold `L_c`, measured in num of tokens. `chunks` should contain overlaps for consistency. Furthermore, chunks should be divided in a good way, e.g., only split on `h1` `h2` `h3` markdown markers.
Each chunk then corresponds to a single node in the system, named as "leaf chunk"s. For each chunk, compute the followings: 1) the embedding (using embedding model APIs, e.g., ollama), 2) a one-sentence description of the content, will be used as advertisements for LLMs to explore. Then, summarization node will be created, simply listing every chunk node in-order with pointers to them + one-sentence description. If the original text is so long that the summarization is longer than `L_c`, do the chunking process again on the summarization node (this time the embedding vector is simply averaging its children's), until we obtain a single root for the document, containing fewer tokens than `L_c`. Compute the average embedding and one-sentence description for the root, and store everything into the system (If the whole document is less than `L_c`, then ofc the raw document is the root).

## Learning signal
The system learns via a way similar to spike timing dependent plasticity -- if two nodes are being accessed sequentially, their relationship is tightened. It only depends on time -- no matter if it is accessed within the same session, in a single response, etc. -- no, it only depends on time, and perhaps sessionID can be used as an auxiliary parameter.

## Weights
To allow a better understanding, I might want to use weights behind some kind of parameterization. We learn a parameteric function acting on two embedding vectors:
$$
W_{ij} := f_w(e_i, e_j; \theta)
$$
and we train this learnable function via the training signal previously mentioned, on-the-fly. Since the system will grow large, we cache the weights computed between nodes and update them periodically in the background; preferrably within seconds to minutes.
The recommendation system allows multi-hop access if the weight connecting nodes strong enough.

## System isolation
To avoid system complexity, this system should only focus on:
- Maintaining the node graph upon vault update / file creation etc.
- Maintaining the trainable weight function and train/cache the weights
- List advertisements upon query
- Pass queries of exact files towards other system (e.g., current existing obsidian mcp service)
- Record queries for training the weights

#research 