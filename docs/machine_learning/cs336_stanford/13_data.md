# 13. Data for Language Model Pretraining

Data collection and processing are central model design choices. A training recipe cannot compensate for missing capabilities, low quality text, excessive duplicates, or a poor mixture of sources. Model developers often disclose architecture and training details more fully than their data sources, both because data curation is competitively valuable and because access and copyright questions are sensitive. This lecture follows data from its source through crawling, extraction, filtering, and dataset assembly, with emphasis on pretraining.

## 1. Where data enters the training pipeline

- **Pretraining** uses large amounts of comparatively raw material, including web pages, code, books, papers, and reference works.
- **Mid-training** uses smaller, higher quality or more targeted mixtures to strengthen capabilities such as long context, coding, and reasoning. Synthetic and instruction data may appear here.
- **Post-training** uses task-oriented data such as conversations, preference or reward data, and environments for reinforcement learning.

These stages are a useful description rather than strict boundaries. A *base model* commonly means a checkpoint before instruction or chat post-training, but developers do not always release intermediate checkpoints. The progression usually trades data volume for more targeted quality. Data work remains labor intensive: many sources, formats, licenses, and failure cases each need separate attention.

## 2. A web crawl is a selective snapshot

A model is trained on downloaded and processed content, not directly on the live internet. A crawler starts from seed URLs, downloads pages, discovers links, and decides which URLs to visit or revisit. It cannot capture everything. Some content requires interacting with an application or submitting a form; some requires authentication or payment. The same URL can show different content over time or by user state, while multiple URLs and mirrors can show the same content.

Access has several distinct constraints. A site's `robots.txt` expresses crawling preferences; rate limits, CAPTCHA systems, and bot blocking create technical limits. Terms of service and content licenses raise separate legal questions. Crawlers must also avoid imposing excessive server load. The lecture cites *Consent in Crisis* to illustrate that website restrictions on AI crawlers and use of content increased after widespread generative AI adoption. A publicly reachable page is therefore not automatically a permissible or practical training source.

Shadow libraries make paywalled books and papers available without the rightsholders' authorization. Their presence in a crawl does not establish legitimate provenance. The lecture returns to this issue when discussing Books3 and copyright litigation.

**Common Crawl** supplies large public web snapshots for researchers who do not run their own crawler. Its WARC files preserve HTTP responses; WET files provide extracted text. HTML-to-text extraction is lossy and consequential: keeping navigation, boilerplate, or missing article text changes the resulting training distribution. The lecture cites DataComp-LM comparisons in which extraction tools such as Trafilatura and Resiliparse outperformed relying on Common Crawl's text extraction. A crawler must also choose revisit frequency, deduplicate mirrored or repeated pages, and respect source restrictions.

## 3. Copyright and provenance in the lecture

This section records the lecture's legal framing and case descriptions, not a general legal rule for selecting a dataset. Copyright normally attaches to original expression once it is fixed; an idea, fact, or algorithm is distinct from a particular expression or implementation. A collection may have its own rights in a creative selection or arrangement without granting rights to every work inside it. The lecture contrasts copyrighted material with works in the public domain and material available under a suitable license.

A license permits uses within its terms. Creative Commons is a family of licenses, so its conditions must be checked rather than treating every CC work as public domain. Commercial licenses are another way to obtain training rights. The lecture also describes US **fair use** as a case-specific assessment of four factors: purpose and character of use, nature of the work, amount used, and effect on the market for the original. None is a mechanical threshold. Copying source material to assemble a dataset, training on it, and reproducing protected output can raise different issues. Copyright questions also extend beyond verbatim memorization, while n-gram overlap alone cannot settle them.

The lecture describes then-recent lawsuits involving model developers, books, and news content. Its key distinction is that courts' treatment of *training* in specific cases did not automatically excuse acquisition of pirated copies. Those rulings were narrow and the area was evolving. Dataset provenance, a source site's access terms, and a model's outputs all require separate consideration. A changed source license and the date at which material was obtained can also matter. The notes do not infer a blanket right to train from any single case or a dataset-level license.

## 4. Direct sources beyond a general crawl

Some sources offer structured bulk access and contain material that a general crawl may capture incompletely:

| Source | Why it is useful | Processing and provenance issues |
| --- | --- | --- |
| Wikipedia | Edited reference articles across many languages; a common high quality target for filters. | Periodic dumps are preferable to crawling. Public editing and dump timing still permit data poisoning. |
| GitHub and other code hosts | Code supports coding tasks and may help broader technical reasoning. | Repositories contain history, forks, copied code, binaries, and varying licenses. Issues and pull requests are separate event data. |
| arXiv | Scientific papers and metadata, often with PDF and sometimes LaTeX source. | Choose how to extract text; verify each paper's license. Bulk access avoids crawling pages one by one. |
| Stack Exchange | Questions and answers resemble useful downstream interactions; votes give a quality signal. | Convert threads and metadata into a training sequence; use the provided data dumps. |
| Project Gutenberg | Books with copyright clearance, often in the public domain. | Check the status and terms of individual works. |

Wikipedia's editorial process improves quality, but the lecture describes an attack in which malicious edits placed just before a scheduled dump could enter a training snapshot even if later reverted. Code likewise needs more than a clone operation: forks and copied dependencies create duplicates, and repository licenses differ. Software Heritage aggregates repository content across code hosts; GH Archive records GitHub activity such as issues, comments, and pull requests. These are different kinds of data from the final source files.

An arXiv submission may provide metadata, a PDF, and LaTeX source. Training on the rendered text or on source markup yields different sequences. The source also mixes paper licenses. Stack Exchange shows that some pretraining text already has an instruction-like question-and-answer structure; model behavior need not arise only from a separate instruction-tuning stage.

## 5. How web filtering evolved

The common pipeline is **obtain raw material → extract text → identify language → remove boilerplate and unwanted content → deduplicate → score quality → choose a mixture**. Each operation changes both the volume and the distribution of training tokens. Filters can be hand-written rules, scores from a language model, or supervised classifiers trained on examples deemed high or low quality.

- **BERT** used Wikipedia and a books corpus. The lecture notes that the books dataset later became unavailable because free access to the books did not imply permission to redistribute the corpus. Its use of whole documents also differed from earlier sentence-focused training data.
- **GPT-2 WebText** used outbound links from Reddit posts above a karma threshold as a human-curation signal. It produced a much smaller, targeted web collection rather than a broad Common Crawl sample.
- **CCNet** combined deduplication, language identification, and a Wikipedia-trained language model's score to select Wikipedia-like pages. The method could be applied to languages with less manually curated data.
- **C4**, created for T5, used explicit heuristics on Common Crawl: sentence and punctuation requirements, boilerplate and bad-word filters, English selection, and rules that also removed much code. It made a large web corpus more usable, while encoding the authors' chosen notion of natural language quality.
- **GPT-3** combined processed Common Crawl, WebText-like material, books, and Wikipedia. It used a quality classifier and fuzzy deduplication, including across overlapping sources.
- **The Pile** assembled many specialized sources, including web text, papers, code, Q&A, email, books, and Wikipedia. Its diversity illustrates that source selection can complement web filtering. Books3, derived from a shadow library, was later removed.
- **Gopher's MassiveWeb** used English selection, deduplication, and controlled rule-based quality filters. **Llama 1** combined CCNet-style web processing, C4, permissively licensed GitHub code, Wikipedia, books, arXiv LaTeX, and Stack Exchange. Its published description enabled a RedPajama replication, although it did not release the original mixture.
- **RefinedWeb** emphasized careful HTML extraction, rules, and deduplication while avoiding an overly narrow learned quality classifier. **FineWeb** extended that approach across many Common Crawl snapshots and added processing including personal-information removal. **Dolma** mixed its own web processing with code, academic papers, Reddit, and other sources; its filters included language identification and toxicity controls.

The examples show recurring choices rather than a simple progression toward one best filter. A restrictive score may improve average document quality but discard useful diversity and leave too few distinct tokens for a large run. A permissive filter provides scale but can admit low quality, repeated, or irrelevant material. Corpus token counts are also easy to misread: a reported training total may include repeated passes, so it need not equal the number of unique tokens.

## 6. Learned quality scores and synthetic transformations

**DataComp-LM (DCLM)** framed data processing as an empirical comparison under standardized training and evaluation. It began with a very large, lightly processed Common Crawl pool, then used language selection, rules, deduplication, and learned quality filtering to retain a small fraction. Its strong filter trained a fastText classifier with instruction and explanatory Q&A data as positive examples and broadly filtered web data as negatives. This produced a useful high quality corpus, while making the definition of “quality” depend on the chosen positive examples and target evaluations.

**Nemotron-CC** responded to the loss of volume from aggressive filtering. It used model-labeled educational value to train a cheaper classifier alongside a DCLM-style score. It also transformed material rather than simply discarding it: lower-scored documents could be rewritten into clearer prose, while higher-scored documents could produce questions, summaries, and extraction tasks. This increased available tokens and changed the kind of learning signal in pretraining. Reported gains still need to be interpreted with the mixture, compute, and evaluation setup in mind.

The practical question is not just which classifier has the highest precision. It is how much useful *unique* data remains at the intended training scale, what capabilities the selected sources cover, and whether synthetic rewrites preserve accurate information. A small-model data comparison provides evidence, but filtering thresholds and mixtures can change as compute grows, as discussed in [lecture 9](09_scaling_laws.md).

## 7. Code data needs its own preparation

**The Stack** collected permissively licensed public code, removed near duplicates, and supplied a large code corpus. **The Stack v2** broadened sources through Software Heritage, repository metadata, and documentation. Its processing addressed binaries, malware, bot activity, duplicate content, personal information, and the distribution of programming languages. Pairing less common source languages with a shared LLVM intermediate representation offered an additional learning signal for languages with less data.

Issues, reviews, and pull requests are event graphs rather than ready-made token streams. A dataset builder must decide how to linearize the events and how much surrounding file context to include with a diff. A one-line edit without its surrounding code may be hard to interpret; an entire file may be expensive or distracting. Structured examples can teach a model both code and the collaborative process around code.

## 8. A permissively sourced alternative

**Common Pile** asked how far a model could go using only material with a documented permissive license or public-domain status. It drew from government text, wikis, academic and educational sources, forums, books, and permissively licensed code. The lecture reports about 8 TB of assembled data and competitive results against several older models, while noting a remaining gap to stronger contemporary comparisons.

Its provenance work exposed two subtle problems. **License laundering** occurs when someone republishes another person's work with a permissive label they had no authority to grant. A permissive license on a dataset as a collection likewise does not automatically cover each underlying item. Common Pile also excluded synthetic text generated by models trained on uncertain sources as a conservative provenance choice. These decisions reduce ambiguity but constrain the available corpus.

The lecture's overall lesson is that the raw web is only the starting point. Extraction, source rights, deduplication, quality filters, and mixture decisions determine which examples a model actually sees. Because these choices are empirical and often only partly disclosed, data construction remains a major opportunity for improving language models.
