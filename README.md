# ChemPigion

ChemPigion extracts reaction structures, conditions and reported outcomes from chemistry articles and their supporting PDFs. It extends Mathus's fast PDF extraction work with source-pinned reaction image evidence from the original RxnIM checkpoint, focused rereads of missed tables, cross-page table recovery and a time limit for supporting-information drawing recovery.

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

## Paper 059, Table S7

The PDF detector grouped S6 and S7 in one crop. The focused table read recovers S7 under its own heading. The review export links each qualifying candidate product to a unique source-pinned RxnIM product box inside the S7 bounds using exact isomeric graph agreement. Reviewers can follow the table, row, product label, box and producer digests from the same review object. Conversion and isolated yield remain distinct fields.

An offline replay of the saved 059 run linked 8 of 8 candidate rows. All 10 selected measurements were preserved. Each link requires source review and the final reaction export remains identical to the saved baseline. This checks the handoff on one development paper. Accuracy and throughput across 10,000 papers remain unmeasured.

## Attribution

- **Mathus ([@Tew12345678910](https://github.com/Tew12345678910))** developed the fast PDF extraction workflow that informed ChemPigion's design, including native table parsing and focused reads.
- **Yufan Chen and coauthors** developed the upstream [ChemEagle system](https://github.com/CYF2000127/ChemEagle). Cite their paper, [Building verifiable databases at scale from the chemical literature via a multi-agent system](https://arxiv.org/abs/2507.20230), for the original system.
- The reaction-image path uses the original RxnIM checkpoint supported by ChemEagle. Credit the [RxnIM project and its paper](https://github.com/CYF2000127/RxnIM) for the underlying image parsing work. See the [upstream acknowledgements](CHEMEAGLE.md#warning-acknowledgement) for related components and [LICENSE.txt](LICENSE.txt) for the original MIT notice.

## Code provenance

This independent branch starts from the [ChemPigion development snapshot](https://github.com/Tew12345678910/ChemEagle/commit/3087f2f). It retains the ChemEagle components used for model inference and PDF extraction. The original upstream documentation is in [CHEMEAGLE.md](CHEMEAGLE.md).
