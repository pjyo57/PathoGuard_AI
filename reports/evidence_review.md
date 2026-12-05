# Medical evidence and retrieval evaluation

The active corpus contains 11 paraphrased passages. Source IDs group passages from the same publication. These passages give literature context for research assessment.

| Evidence | Source checked | Coverage |
| --- | --- | --- |
| E001 | [Gasparrini et al., 2017 update](https://pubmed.ncbi.nlm.nih.gov/28782737/) | Separate, well-formed glands in pattern 3 |
| E002, E003, E007, E008 | [2014 ISUP consensus](https://pubmed.ncbi.nlm.nih.gov/26492179/) | Patterns 4 and 5, five Grade Groups and changes to the historical score scale |
| E004 | [Sehn, Recent Updates and Controversies](https://pubmed.ncbi.nlm.nih.gov/30228708/) | Occasional poorly formed or fused glands among well-formed glands. The 2014 ISUP consensus independently supports this point. |
| E005, E006 | [2019 ISUP consensus](https://pmc.ncbi.nlm.nih.gov/articles/PMC7382533/) | Reporting mixed patterns and variation around the Grade Group 1/2 boundary |
| E009 | [Signoretti et al., prostate basal cell marker study](https://pubmed.ncbi.nlm.nih.gov/11106548/) | Benign basal cell compartment and p63 |
| E010 | [SICAPv2 patch labeling study](https://pubmed.ncbi.nlm.nih.gov/38968206/) | Majority-vote patch labels and mixed patterns |
| E011 | [Benign mimics of prostate cancer](https://pubmed.ncbi.nlm.nih.gov/33070957/) | Benign processes that can resemble carcinoma |

E006 now refers to explicit discussion of grading variability in the 2019 consensus. The previous [2019 proposed recommendations](https://pubmed.ncbi.nlm.nih.gov/31279442/) addressed several controversies. E007 and E008 cite the [2014 primary consensus](https://pubmed.ncbi.nlm.nih.gov/26492179/) for the grade groups and historical score statement. E007 previously cited an [ISUP editorial](https://pubmed.ncbi.nlm.nih.gov/27150257/). E008 now has a historical-grading topic. E009 and E011 are the benign-tissue evidence.

## Original reproducibility benchmark

The eight original question texts, corpus and metrics are frozen in the original evaluation script, its historical corpus fixture and the original report. The historical corpus is evaluation data. The Streamlit dashboard uses the active corpus for assessments.

## Expanded development benchmark

There are 11 answerable and four unanswerable queries. The latter cover unrelated subject matter and questions outside the corpus's scope. Reproduce with python -m evaluation.evaluate_retrieval_expanded. The JSON report records expected and retrieved evidence IDs for each query.

| Method | Recall@3 | Hit Rate@3 | MRR@3 | No result on unanswerable queries |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.864 | 0.909 | 0.818 | 0/4 |
| TF-IDF | 0.818 | 0.909 | 0.773 | 0/4 |
| Hybrid RRF | 0.818 | 0.909 | 0.758 | 0/4 |

BM25 retains the default on the basis of both development benchmarks. The expanded set was authored alongside the corpus and its labels require independent review. Every method returned lexical matches for all four unanswerable queries. A nonempty rank list is insufficient to answer a question. The report uses predefined topic constraints and makes the absence of in-scope literature visible.

The NC demo can show benign sources or deliberately omit them to exercise the insufficient-evidence path. The reliability decision is computed independently. The evidence tests check citation IDs, URLs and display behavior. Medical expert review and evaluation against real vision outputs remain pending.
