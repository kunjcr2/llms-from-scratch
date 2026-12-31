# 14. Data Processing, Deduplication, and Mixing

Building on [lecture 13](13_data.md), this lecture follows the pipeline from raw HTML and PDFs to transformed text, filtered documents, deduplicated corpora, and a training mixture. Most of the discussion concerns pretraining; the final section covers synthetic post-training data, especially for software engineering. The recurring constraint is the training budget: good data choices depend on how many tokens the model will consume and how much distinct data is available.

## 1. Transforming raw documents into text

HTML extraction removes boilerplate such as navigation, advertisements, headers, and footers while retaining the main content. The boundary is imperfect: navigation might itself be useful when learning how websites work. Converting a hierarchical or visual document into a token sequence is inherently lossy. Simple tables can become Markdown, but nested tables and images require more difficult approximations.

Most HTML-to-text processing is rule-based because it must be extremely fast. These tools still make mistakes, and extraction quality affects downstream model performance. The lecture cites comparisons on extended DCLM evaluations in which Resiliparse performed well relative to other extraction tools, including Trafilatura. A model-based intervention could help, but would need to justify its extra cost at web scale.

PDFs introduce additional problems, illustrated by the FinePDFs work:

- Common Crawl contains PDFs, but some are truncated because of file size limits and must be fetched again. A URL does not always reveal the file type before download.
- Scanned pages require OCR; vision-language models can extract text, at substantially greater cost than ordinary HTML processing.
- PDF preserves layout rather than explicit semantic structure. Unlike HTML headings and paragraphs, reading order and document structure may need to be reconstructed.
- Extracted text still needs cleanup and filtering. The lecture motivates PDFs as a relatively small but potentially valuable part of the web, with higher average informational value than arbitrary HTML pages.

## 2. Filtering as learning a target distribution

Let **T** be a small target collection representing the desired data and **R** a much larger raw pool. Filtering learns a scoring function and selects documents from R that resemble T. Applications include language identification, domain selection, quality filtering, and toxicity filtering. The filter must generalize beyond the target examples while remaining cheap enough to score potentially tens or hundreds of trillions of tokens. Aggressive pipelines may retain only a single-digit percentage of the pool.

Two common approaches fit this framework:

| Approach | Training signal | Document score |
| --- | --- | --- |
| Generative | Fit a small language model to T, such as a KenLM 5-gram model. | Likelihood or perplexity under that model; lower perplexity indicates greater similarity to T. |
| Discriminative | Treat T as positives and a random sample of R as negatives, possibly balancing classes. | A classifier score used for thresholding or stochastic selection. |

fastText is common for discriminative filtering because its lightweight, typically linear bag-of-features classifier is fast. Large models can supply labels for a small subset, then a cheaper classifier can extend those judgments to the full pool. This makes filtering practical without running the expensive teacher on every document.

**Quality is a choice of target, not a universal property.** Selecting mathematical writing, educational code, and encyclopedia-like prose produces different training distributions. Learned filters encode those choices and can reduce diversity. The lecture contrasts earlier reluctance to introduce this bias with the growing use of model-based filtering to spend limited training compute more effectively.

### Examples of the framework

- **Language identification:** Meta's fastText models discussed in the lecture support 176 languages and were trained using multilingual sources such as Wikipedia and translation sites. Choose a score threshold to retain a language. Short text, code-switching, and dialects remain complications even though ordinary language identification is comparatively straightforward.
- **OpenMathText:** Combine rules detecting LaTeX, a KenLM model trained on ProofPile, and a fastText mathematical-writing classifier. Text containing LaTeX can pass with a lower classifier threshold than text without it. The lecture reports a roughly 15-billion-token corpus and stronger math results than a comparison trained on much more untargeted data.
- **GPT-3:** Use Wikipedia, WebText-style pages linked from popular Reddit posts, and books as positive quality examples, with sampled web documents as negatives.
- **Llama 1:** Use pages referenced by Wikipedia as positives; these are distinct from Wikipedia articles themselves.
- **phi-1:** Start with Python code from The Stack, have GPT-4 judge educational value on about 100,000 examples, then train a cheaper Random Forest classifier to select from the larger pool. The lecture reports better learning efficiency than using the raw pool.
- **Toxicity:** Jigsaw Toxic Comments provides annotations on Wikipedia talk-page comments that can train a classifier for unwanted content. The same classification machinery applies, with the retention decision reversed for toxic examples.

### Why the best threshold depends on the training run

A fixed score such as 0.9 is not an intrinsically optimal cutoff. Strict filtering raises average quality but reduces the number of distinct tokens. With a short training budget, high quality examples are especially valuable. With a longer budget and a fixed pool, the strict subset may be exhausted and repeated while the broader pool still supplies new examples.

The lecture illustrates this with a preliminary 157-million-parameter experiment on a small Common Crawl pool. Strongly filtered DCLM data improves loss quickly, including over some repeated passes, but eventually overfits. A broader, lightly filtered pool starts worse yet can continue improving and eventually outperform the smaller subset. This is a finite-data tradeoff; it does not imply that adding more distinct high quality data would be undesirable.

Repeated runs and confidence intervals would strengthen these comparisons. The speaker notes that expensive pretraining experiments often omit them and reports that their observed pretraining trends have generally been stable.

## 3. Deduplication: remove redundant training signal

Filtering assesses individual examples; deduplication compares examples with one another. Mirrors, repository forks, copied licenses, repeated headers and footers, and templated pages all introduce redundancy. Near duplicates can differ only in punctuation or a substituted entity. The lecture cites a C4 audit that found one product description approximately 61,000 times.

Deduplication improves compute efficiency by removing repeated information and can reduce memorization, including associated privacy and copyrighted-text concerns. **Decontamination** applies related matching methods to keep evaluation material out of training data.

Three decisions define a deduplication policy:

1. **Unit:** sentence, paragraph, document, or another span.
2. **Match:** exact equality, a shared subitem, or sufficient overlap among subitems.
3. **Action:** remove every occurrence, retain one representative, or remove only a repeated span.

Exact deduplication hashes each item, groups matching values, and retains one copy. This fits a parallel MapReduce-style implementation. The lecture describes C4's use of exact three-sentence spans: removing repeated spans can break document coherence, so the deduplication unit has consequences beyond corpus size.

Near deduplication cannot afford to compare every pair of documents: that would require O(N^2) comparisons. Hash-based methods generate likely matches efficiently, although total cost still depends on text volume, signature size, and the number of candidate pairs. Deduplication must also operate **across sources**, since individually deduplicated datasets may overlap substantially.

## 4. Jaccard similarity and MinHash

Represent documents as sets A and B of subitems. Their Jaccard similarity is

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}.
$$

For A = {1, 2, 3, 4} and B = {1, 2, 3, 5}, the intersection has size 3 and the union size 5, giving J = 0.6. Disjoint sets have similarity 0 and identical nonempty sets have similarity 1. A near-duplicate rule can require J to exceed a threshold such as 0.99.

**MinHash** connects this similarity measure to collisions. Under a uniformly random ordering of the universe, select the first element present in each set. Equivalently, assign random ranks and retain the minimum rank:

$$
m_h(A)=\min_{a\in A}h(a),\qquad
\Pr[m_h(A)=m_h(B)]=J(A,B).
$$

The identity is exact for an ideal random permutation without rank ties. The proof considers the first element of A union B in the random order. Every element is equally likely to come first. The two minima agree exactly when that first element belongs to the intersection, which occurs with probability |A intersection B| / |A union B|.

Using several independent orderings gives a signature. The fraction of corresponding signature entries that match estimates Jaccard similarity; the lecture's example estimates 0.6 from 100 hash functions. Computing signatures separately makes it possible to group matching values without first enumerating all pairs. However, one collision is only probabilistic evidence and does not establish that similarity exceeds a desired threshold.

## 5. MinHash locality-sensitive hashing

Locality-sensitive hashing (LSH) amplifies the preference for similar pairs to collide. Divide n = br independent MinHash signature entries into **b bands**, each with **r rows**. A pair becomes a candidate if every corresponding entry agrees in at least one band. Entries within a band use AND; bands use OR. Agreement means each entry matches its counterpart in the other document, not that all entries within one signature have the same value.

If s = J(A,B), then

$$
\Pr[\text{one band matches}]=s^r,
\qquad
\Pr[\text{at least one band matches}]=1-(1-s^r)^b.
$$

The second expression follows by subtracting the probability that every band fails. For s = 0.8, b = 5, and r = 10, the candidate probability is approximately 0.43. Plotting candidate probability against similarity gives an S-shaped curve rather than the straight line from a single MinHash entry.

- Increasing **r** at fixed b makes a band harder to match and moves the transition toward higher similarities.
- Increasing **b** at fixed r gives more opportunities to match and moves the transition toward lower similarities.
- Choosing larger signatures can sharpen discrimination around a desired region, at greater computation and storage cost. The lecture cites a configuration with 20 bands and 450 rows per band.

A common approximate transition location is

$$
s_*\approx b^{-1/r}.
$$

At this value, s_*^r = 1/b, so the candidate probability is 1 - (1 - 1/b)^b, approaching 1 - exp(-1), or about 0.632. This is a transition heuristic, not a deterministic cutoff or an exact 50% point. LSH still admits false positives and false negatives; candidate pairs can be checked against the actual similarity criterion before removal.

## 6. Mixing sources under finite data budgets

After processing each source, choose mixture weights p_i with p_i >= 0 and sum_i p_i = 1. Manual weights, uniform weights over sources, and weights proportional to source token counts are common baselines. Proportional mixing can let a huge low quality source dominate; uniform mixing can heavily repeat a small source. Quality alone also cannot rank every source: code, literature, and scientific papers provide different capabilities.

For source i containing D_i distinct tokens and a total training budget T, its expected token allocation and number of passes are

$$
T_i=p_iT,\qquad e_i=\frac{p_iT}{D_i}.
$$

Consider 10 trillion lower quality tokens and 10 billion higher quality tokens, a 1-trillion-token training budget, and equal mixture weights. The lower quality source receives 500 billion tokens, or **0.05 epochs**; the higher quality source also receives 500 billion tokens, or **50 epochs**. The latter can waste compute or overfit. Total training tokens count exposures, including repeats, rather than distinct tokens.

Mixtures are typically realized by sampling a source for each sequence and filling a batch with sequences from multiple sources. Sampling is not usually performed separately for every token, nor must each training step be devoted to only one source. Mixing within batches helps reduce variance.

**UniMax** makes repetition limits explicit: seek uniform source allocation subject to a maximum number of epochs per source. With cap E_i, the constraint is p_i T <= E_i D_i. Once a small source reaches its allocation limit, remaining tokens must come from other sources. A cap is a chosen constraint, not evidence that the capped number of passes is always beneficial.

## 7. Learning a mixture with proxy runs

Regression-based methods such as RegMix and Olmix replace manual weight selection with a cheaper empirical optimization:

1. Sample candidate mixtures, often from a Dirichlet distribution over source weights.
2. Train a collection of small proxy models, each on a candidate mixture.
3. Measure target loss or downstream performance for each run.
4. Fit a regression from mixture weights to the measured objective, using methods such as linear or log-linear models or boosted trees.
5. Optimize the fitted predictor and use the resulting mixture for the larger training run.

This resembles scaling-law experiments: use affordable runs to guide an expensive decision. Proxy size trades cost against fidelity, while the regression, sampling distribution, and evaluation target all affect the answer. An objective dominated by coding benchmarks will predictably favor code and may neglect capabilities such as poetry. Even without direct test-example contamination, repeated mixture optimization can overfit the chosen evaluation suite.

Two extrapolations need particular care. First, optimizing a regression can select extreme mixtures poorly covered by the proxy runs, exploiting prediction errors. Second, a mixture that is good at small scale may fail at large scale because model capacity and token budgets change. Empirical transfer is useful evidence, not a guarantee.

### Preserve repetition behavior when scaling

A small run may favor a tiny high quality source because it never exhausts it. Reusing those weights for a long run can create many repetitions and overfitting. Two remedies discussed in the lecture are:

- **Epoch caps:** constrain large-run allocations using the actual source sizes.
- **Simulated epoching:** downsample every proxy source by the ratio of small-run to large-run token budgets. If the proxy trains on 10 billion tokens and the final run on 1 trillion, keep 1/100 of each source for the proxy.

Writing this ratio as alpha gives T_small = alpha T_large and D_i,small = alpha D_i,large. Therefore p_i T_small / D_i,small equals p_i T_large / D_i,large: each candidate mixture experiences the intended repetition rate already in the proxy experiment. This exposes data scarcity instead of letting the proxy assume an effectively unlimited high quality pool. Very small sources require care because downsampling and rounding can leave too little representative data or remove them entirely.

Mixture components need not correspond to separately acquired datasets. A broad corpus such as Common Crawl can be partitioned by topic and quality score, producing a topic-by-quality grid whose cells become components, alongside additional curated sources.

## 8. Synthetic post-training data

Post-training data is more task-dependent than broad pretraining text. A common recipe defines environments, supplies tasks or prompts, and collects responses or trajectories from a capable teacher. Humans can supply or review data, but model-generated responses make larger collections practical. The teacher must produce useful learning examples; benchmark strength alone does not determine teaching quality.

**OpenThoughts** illustrates reasoning-data construction across math, science, and code. It combined human question sources such as Stack Exchange and NuminaMath with synthetic sources. The lecture describes about 1.2 million response examples, including multiple generations per question, rather than 1.2 million distinct questions. Its experiments found that selected source subsets could outperform indiscriminately combining all sources, multiple responses per question helped, and basic answer filtering did not help in that setup. QwQ-32B was a better teacher than DeepSeek-R1 in the reported comparison despite being a smaller, less capable model by other measures. These are empirical findings for that pipeline, not universal rules.

Agentic coding data adds repository state, dependencies, tool use, and potentially execution feedback:

| Work discussed | Construction idea | Main implication |
| --- | --- | --- |
| SWE-smith | Prepare usable repository environments, introduce code changes or bugs to generate tasks, and verify task instances. The lecture reports around 50,000 tasks. | Real repositories can support automatically generated software engineering problems. |
| SWE-Zero | Generate trajectories for real GitHub pull-request tasks without code execution feedback, using an OpenHands scaffold and a strong Qwen teacher. The lecture reports about 300,000 trajectories plus a smaller execution-feedback collection. | Avoiding repository-specific execution environments removes a major dependency and installation bottleneck. |
| SWE-rebench and subsequent scaling | Collect many repository and pull-request tasks; execution-free generation can also use tasks whose environments cannot be made runnable. The lecture describes a subsequent collection reaching about 12 million trajectories. | Relaxing environment requirements expands the available task pool and permits much larger trajectory datasets. |

Execution-free generation still permits basic repository inspection, such as searching and reading files. It requires enforcing tool restrictions and filtering trajectories where the teacher tries to execute code anyway. The lecture motivates this approach with a comparison in which strong models retained much of their task performance without execution feedback, while still performing better when execution was available. Some exact counts and stage descriptions in the supplied transcript are unclear; the central distinction is broad execution-free generation followed by additional training with execution-feedback trajectories.

Prompts can be fully synthetic, pair real environments with synthetic tasks, or use real tasks from development history. These choices trade realism, verification cost, and scale. As datasets move from standalone reasoning answers to software engineering trajectories, preparing environments and designing tasks become as consequential as generating the responses.
