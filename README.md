# ChemPigion

ChemPigion is a full-paper extension of [ChemEagle](https://github.com/CYF2000127/ChemEagle). It extracts reaction structures, conditions, and reported outcomes from chemistry articles and their supporting information (SI). It adds PDF layout analysis, targeted rereads of missed tables, cross-page recovery, and bounded processing for difficult SI drawings. The original ChemEagle RxnIM checkpoint supplies reaction-image evidence that can be traced to the exact source crop.

## Architecture

```mermaid
flowchart TD
    A["Article and supporting PDFs"] --> B["Source inventory and PDF layout"]
    B --> C["Text, table regions, and image crops"]
    C --> D["Original RxnIM on image crops"]
    C --> E["Sol reads figures and missed table sections"]
    C --> F["Terra reads narrative and supporting text"]
    C --> G["Cross-page tables and bounded drawing recovery"]
    D --> H["Source checks and evidence linking"]
    E --> H
    F --> H
    G --> H
    H --> I["Extracted reaction records"]
    H --> J["Source review candidates"]
    H --> K["Batch receipts and request profiles"]
```

*Figure 1. ChemPigion processes one article and its supplementary PDFs as a family. GPU layout and native RxnIM can run separately from hosted extraction.*

1. **Prepare the source.** Identify the article and its SI files, record source hashes, and retain page positions for text and image crops.
2. **Read structures and measurements.** Run native RxnIM on the detected crops. Read tables and schemes with Sol and use Terra for narrative and SI text. Retain printed measurement types, bounds, and footnotes where extracted.
3. **Recover missing context.** Reread individual tables that share a detector crop, check table continuations across pages, and isolate SI drawing recovery so an unusually slow crop can be retried or flagged.
4. **Link evidence and export.** Use page, section, row, product label, and graph agreement to attach source evidence. Export reaction records and separate candidates that require source review. Batch receipts track the staged outputs and request profiles record model usage.

## Comparison with original ChemEagle

| | Original ChemEagle | ChemPigion |
| --- | --- | --- |
| Workflow | Multi-agent extraction from reaction graphics and related context | PDF workflow covering an article and its SI as one family |
| Image recognition | RxnIM and the ChemEagle image-agent toolchain | Reuses the original RxnIM checkpoint and preserves crop identity for review |
| Tables | Table and figure interpretation within the agent workflow | Focused rereads of individual table sections and recovery of cross-page tables |
| Source evidence | Original agent outputs and confidence information | Page, heading, crop, row, and producer references where available |
| Batch operation | Original agent workflow | Separate layout and RxnIM preparation, bounded SI drawing recovery, and staged batch receipts |

### Ten-article regression

The original ChemEagle run and an earlier full-article configuration of the ChemPigion architecture were scored against the same historical references. The benchmark sampled one annotated region per article across ten articles. The full-article configuration also processed other detected regions, so the request totals reflect different workloads.

| Selected check | Original ChemEagle run | Earlier ChemPigion full-article configuration |
| --- | ---: | ---: |
| Exact reported yields | 19/153 (12.4%) | 153/153 (100%) |
| Product connectivity, ignoring stereochemistry | 75/134 (56.0%) | 114/134 (85.1%) |
| Recorded model requests | 104 | 107 |

Four historical graph references were later disputed. The table keeps the original denominators so both columns use the same reference set. Whole-paper recall, complete reaction accuracy, stereochemistry, and conditions fall outside this benchmark. These scores belong to the recorded configurations. The standalone branch was not rerun on the ten articles for this README.

### Three-family article and SI checks

A separate development comparison used articles 011, 059, and 075 with their supporting PDFs. The comparator was an earlier full-paper ChemEagle configuration. Original ChemEagle has no matched run on these three families.

| Source and selected check | Earlier full-paper configuration | ChemPigion development run |
| --- | ---: | ---: |
| 011 · Exact yields and binding to the correct entries | 20/20 each | 20/20 each |
| 011 · Yield basis | 16/16 | 16/16 |
| 059 · Article yields and entry bindings | 9/9 each | 9/9 each |
| 059 · S7 measurements in final reaction records | 0/10 | 0/10 |
| 075 · Product connectivity | 4/4 | 4/4 |
| 075 · Exact stereochemistry against printed SI names | 1/4 | 4/4 |
| 075 · Complete SI outcome bundles (yield, mass, and ee) | 4/4 | 4/4 |

ChemPigion also recovered **7/7 rows and 10/10 printed yields** for the selected 059 cross-page tables as review candidates. The 075 structures and stereo references both drew on the printed SI compound names. These focused checks show where the workflow gained or preserved coverage. They leave population-level accuracy and review effort unmeasured.

## Recovery example · Paper 059, Table S7

```mermaid
flowchart LR
    A["One crop contains S6 and S7"] --> B["Locate the S7 heading and bound its section"]
    B --> C["Reread S7 and retain measurement types"]
    A --> D["Locate native RxnIM product boxes"]
    C --> E["Match each product to a unique box within S7"]
    D --> E
    E --> F["8 candidate rows with 10 source measurements"]
```

*Figure 2. The S7 handoff joins table values to image evidence within the same source section.*

The focused read recovered eight NMR conversion values and two isolated yields. The saved-run replay linked **8/8 candidate rows** to unique RxnIM product boxes using exact isomeric graph agreement inside the S7 section. All ten values retained their measurement type, including the printed less-than bound. The rows carry `source_review_required` and the final reaction export is unchanged.

The bounded 059 extraction took **8m 43s** with its layout and native RxnIM outputs already prepared. It recorded **56 hosted calls and zero failed calls**. SI drawing recovery accounted for **44.3s**. The earlier unbounded attempt took about **1h 44m**. The runs had different load and execution conditions, so these are observed timings. Sustained throughput, account billing, and 10,000-paper performance remain open measurements.

## Run the pipeline

Use the [ChemEagle model and environment setup](CHEMEAGLE.md) for the PDF detector, OCR and original reaction image checkpoint. Configure an OpenAI-compatible endpoint using `BASE_URL` and `API_KEY`. The example uses the model aliases from the development run.

Prepare a benchmark manifest and source directory using the [benchmark guide](benchmarks/full_pipeline/README.md). Run the commands from the repository root.

```bash
export PYTHONPATH=.
python benchmarks/full_pipeline/prepare_batch_layouts.py manifest.json sources layouts --figure-route research --device cuda
python benchmarks/full_pipeline/prepare_native_rxnim_results.py \
  manifest.json sources layouts native --device cuda --all-figure-crops
python benchmarks/full_pipeline/run_verified_batch.py manifest.json sources output \
  --layout-root layouts --native-rxnim-result-dir native \
  --figure-route research --figure-model gpt-6.2-sol --text-model gpt-6.1-terra \
  --rxnim-policy all --rxnim-native-only --si-spectrum-ocr \
  --recover-si-spectrum-drawings --bounded-si-drawings --si-drawing-timeout 60 \
  --verify-si-drawing-labels --review-crosspage-si-tables \
  --table-graph-review-model gpt-6.2-sol --scaffold-legend-model gpt-6.1-terra
```

Use `--opsin-jar` and `--opsin-java` on the batch command to enable local name resolution with a configured OPSIN installation. Layout preparation and RxnIM can run on HPC. The batch runner checks source PDFs and crop identities before accepting worker results.

## Attribution

ChemPigion extends the original ChemEagle system by Yufan Chen and coauthors. Cite their paper for the underlying multi-agent system. [ChemEagle research paper](https://arxiv.org/abs/2507.20230)

The image pipeline uses the original RxnIM checkpoint supported by ChemEagle. Credit the RxnIM authors for reaction image parsing. [RxnIM project and paper](https://github.com/CYF2000127/RxnIM)

The original MIT copyright notice and the acknowledgements for related components are retained. [License](LICENSE.txt) · [ChemEagle documentation](CHEMEAGLE.md)

## Code provenance

The standalone branch starts from the ChemPigion development snapshot and retains the ChemEagle components used for model inference and PDF extraction. [Development snapshot](https://github.com/Tew12345678910/ChemEagle/commit/3087f2f)
