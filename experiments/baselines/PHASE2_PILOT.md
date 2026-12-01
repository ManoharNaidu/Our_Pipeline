# Phase 2 pilot: FLAG (LLM text) on our graphs

Status: pilot done 2026-11-28; **full generation not started** (needs the user's go-ahead, > 8 GPU-h).

Setup (DECISIONS B21–B23): FLAG-Reproduce code unchanged, cosine sampler (2 hops, top_k 3) on our graphs, gemma-2-9b-it bf16 via vLLM, greedy, 550 new tokens, 1,200 chars per text, 500 random subgraphs, both kinds. GPU: A100-SXM4-40GB.

| Dataset | Subgraphs | Kind | Sample s | Format failures /500 | Prompt tok (mean) | Generated tok (mean) | Full-run GPU-h |
|---|---:|---|---:|---:|---:|---:|---:|
| yelpchi | 67,395 | discriminative | 313 | 0 | 1813 | 268 | 11.7 |
| yelpchi | 67,395 | residual | 200 | 13 | 1852 | 143 | 7.5 |
| amazonvideo | 37,126 | discriminative | 166 | 1 | 1057 | 233 | 3.4 |
| amazonvideo | 37,126 | residual | 104 | 4 | 1096 | 124 | 2.2 |

Total: ~24.8 GPU-h (~6.5 h wall-clock on 4 GPUs, sharded with FLAG's --num-shards). Then encode (MiniLM, minutes) and 2 datasets × 2 backbones × 25 GNN runs (CPU-bound, ~1–1.5 h per cell as in Phase 1(b)).

## AmazonVideo prompt (example, discriminative)

```
Don't have extra blank lines and symbols after Answer! 
Prompt: You are provided with a list of Amazon Instant Video product reviews. Each review is classified as either fraudulent or legitimate based on its content and the behaviour of its author.
Your task is to generate a brief causal text for each review that directly relates to classifying it as either fraudulent or legitimate. Ensure that the generated text is specific to the review and reflects features that help distinguish between these two categories.
Here is the format for the input, one entry per review:
1. [review 1]
2. [review 2]
3. [review 3]
...
For each review, generate the causal text as follows:
1. [Generated causal text for review1]
2. [Generated causal text for review2]
3. [Generated causal text for review3]
...
Remember: Each review's causal text should occupy only one single line.
Question: The reviews of these users are as follows:
1. [This series has it all in the &#34;crime&#34; solving genre:  Great cast, humor, story lines and gadgetry to keep you coming back for more.  Especially enjoy the new addition replacing Kate's character.]
2. [This show involves very appealing characters involved in entirely unrealistic spy adventures.  But it's really fun to watch each assignment progress.  When bad things happen the edge is taken off so the entire family can watch.  I would recommend this show to anyone.]
3. [Wasn't sure about this when I started watching, but it's got me hooked. If you're tired of shoot'm ups and want to watch something that is intelligently written about a world most of us know littl
...
```

Example outputs (first 2 nodes): discriminative: ["Positive sentiment and detailed description of the show's elements suggest a legitimate review.", "Positive sentiment, family-friendly description, and recommendation indicate a legitimate review."]; residual: ["The weather was pleasant today.", "I enjoyed a cup of coffee this morning."]

