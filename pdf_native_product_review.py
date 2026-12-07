"""Review repeated optimization products using source-pinned RxnIM boxes.

A second model's answer is a candidate, never a verified graph or replacement.
"""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from PIL import Image
from rdkit import Chem, rdBase


def _graph(value, *, stereo):
    if not isinstance(value, str) or not value or '*' in value:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(value)
    return Chem.MolToSmiles(mol, isomericSmiles=stereo) if mol and mol.GetNumAtoms() else None


def _label(value):
    return value.strip().casefold() if isinstance(value, str) else ''


def eligible_cases(figures, reactions, native_by_figure):
    """Select one native product box and one repeatedly used labeled product."""
    by_figure = defaultdict(list)
    for row in reactions:
        if row.get('figure_role') == 'optimization' and row.get('figure_id'):
            by_figure[row['figure_id']].append(row)
    for figure in figures:
        identifier = figure.get('figure_id')
        rows = [row for row in by_figure.get(identifier, []) if row.get('products')]
        native = native_by_figure.get(identifier) or {}
        producer = native.get('native_producer') or {}
        products = [item for template in native.get('native_templates') or []
                    for item in template.get('products') or [] if isinstance(item, dict) and item.get('bbox')]
        if len(rows) < 2 or len(products) != 1 or not producer.get('image_sha256') or not producer.get('templates_sha256'):
            continue
        extracted = [row.get('products') or [] for row in rows]
        if any(len(items) != 1 or not isinstance(items[0], dict) for items in extracted):
            continue
        labels = {_label(items[0].get('label')) for items in extracted}
        graphs = {_graph(items[0].get('smiles'), stereo=True) for items in extracted}
        if len(labels) != 1 or '' in labels or len(graphs) != 1 or None in graphs:
            continue
        box = products[0]['bbox']
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not 0 <= v <= 1 for v in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            continue
        yield figure, rows, native, list(box), next(iter(labels))


def _warning(review):
    return {k: review[k] for k in ('figure_id', 'label', 'candidate_smiles', 'model', 'image_sha256',
                                   'templates_sha256', 'native_bbox', 'pixel_bbox')} | {
        'status': 'source_review_required', 'reason': ('localized_product_differs_from_full_figure'
        if review['status'] == 'disagreement' else 'localized_product_review_abstained')}


def annotate_reviews(reactions, reviews, *, flag_abstentions=False):
    """Attach warnings without changing the extracted structures."""
    statuses = {'disagreement', 'abstained'} if flag_abstentions else {'disagreement'}
    by_id = {review['figure_id']: review for review in reviews if review.get('status') in statuses}
    count = 0
    for row in reactions:
        review = by_id.get(row.get('figure_id'))
        if not review:
            continue
        for product in row.get('products') or []:
            if isinstance(product, dict) and _label(product.get('label')) == review['label']:
                product['native_product_crop_review'] = _warning(review)
                count += 1
    return count


def read_with_model(image, model, client, cache_dir=None):
    import llm_client as llm
    from pdf_structure_review import _image_part
    from pdf_targeted import _cached_response, _response_cache_key

    prompt = ('Read the molecular structure explicitly drawn in the image. Return JSON with label and smiles. '
              'Preserve ring connectivity, substituent positions and visible stereochemistry. '
              'Use null for label or smiles if uncertain. Do not infer from a name.')
    message = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt},
        _image_part(image, (0, 0, image.width, image.height))]}]
    options = llm.model_kwargs(model, max_tokens=2500)
    def parse(raw):
        value = llm.loads_lenient(raw)
        if not isinstance(value, dict):
            raise ValueError('Invalid localized product response')
        label, smiles = value.get('label'), value.get('smiles')
        if type(label) is int and label > 0:
            label = str(label)
        if (label is not None and not isinstance(label, str)) or (smiles is not None and not isinstance(smiles, str)):
            raise ValueError('Invalid localized product response')
        return {'label': label, 'smiles': smiles}
    def request():
        response, _ = llm.final_json_call(client, model, message, options, stream=True, max_rounds=1)
        if len(response.choices) != 1 or response.choices[0].finish_reason != 'stop':
            raise ValueError('Incomplete localized product response')
        raw = response.choices[0].message.content
        return parse(raw), raw
    if cache_dir is None:
        return request()[0]
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    key = _response_cache_key(client, model, options, message)
    return _cached_response(Path(cache_dir) / f'{key}.json', key, parse, request)


def review_native_products(figures, reactions, native_by_figure, model, client, cache_dir=None, *, image_root=None,
                           reader=None, flag_abstentions=False):
    reviews = []
    for figure, rows, native, box, label in eligible_cases(figures, reactions, native_by_figure):
        path = Path(figure['image'])
        if image_root is not None:
            path = Path(image_root) / path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        producer = native['native_producer']
        if digest != producer.get('received_image_sha256', producer['image_sha256']):
            raise ValueError('Native product crop source differs from producer')
        with Image.open(path) as source:
            image = source.convert('RGB')
        pad = .02
        x1, y1, x2, y2 = box
        pixel = [max(0, int((x1-pad)*image.width)), max(0, int((y1-pad)*image.height)),
                 min(image.width, int((x2+pad)*image.width)), min(image.height, int((y2+pad)*image.height))]
        if pixel[0] >= pixel[2] or pixel[1] >= pixel[3]:
            raise ValueError('Invalid native product crop')
        answer = (reader or read_with_model)(image.crop(pixel), model, client, cache_dir)
        candidate_label, candidate = _label(answer.get('label')), answer.get('smiles')
        predicted = _graph(candidate, stereo=True)
        existing = _graph(rows[0]['products'][0].get('smiles'), stereo=True)
        status = 'abstained' if not predicted or candidate_label != label else ('agreement' if predicted == existing else 'disagreement')
        reviews.append({'figure_id': figure['figure_id'], 'label': label, 'candidate_label': candidate_label or None,
                        'candidate_smiles': candidate if predicted else None, 'model': model, 'status': status,
                        'image_sha256': producer['image_sha256'], 'templates_sha256': producer['templates_sha256'],
                        'native_bbox': box, 'pixel_bbox': pixel})
    return reviews, annotate_reviews(reactions, reviews, flag_abstentions=flag_abstentions)


def audit_native_product_reviews(figures, reactions, native_by_figure, reviews, *, image_root=None,
                                 flag_abstentions=False):
    """Check source binding and ensure recorded disagreement warnings are exact."""
    cases = {f['figure_id']: (rows, native, box, label) for f, rows, native, box, label in
             eligible_cases(figures, reactions, native_by_figure)}
    if len({x.get('figure_id') for x in reviews}) != len(reviews):
        raise ValueError('Duplicate native product crop review')
    if set(cases) != {x.get('figure_id') for x in reviews}:
        raise ValueError('Incomplete native product crop reviews')
    by_id = {figure['figure_id']: figure for figure in figures}
    for review in reviews:
        case = cases.get(review.get('figure_id'))
        if not case:
            raise ValueError('Invalid native product crop review source')
        rows, native, box, label = case
        producer = native['native_producer']
        candidate = _graph(review.get('candidate_smiles'), stereo=True)
        if review.get('candidate_smiles') is not None and not candidate:
            raise ValueError('Invalid native product crop candidate')
        original = _graph(rows[0]['products'][0].get('smiles'), stereo=True)
        expected = ('abstained' if not candidate or review.get('candidate_label') != label
                    else 'agreement' if candidate == original else 'disagreement')
        if (review.get('label') != label or review.get('native_bbox') != box
                or review.get('image_sha256') != producer['image_sha256']
                or review.get('templates_sha256') != producer['templates_sha256']
                or not isinstance(review.get('model'), str) or review.get('status') != expected):
            raise ValueError('Invalid native product crop review source')
        pixel = review.get('pixel_bbox')
        if (not isinstance(pixel, list) or len(pixel) != 4 or any(type(v) is not int for v in pixel)
                or pixel[0] < 0 or pixel[1] < 0 or pixel[0] >= pixel[2] or pixel[1] >= pixel[3]):
            raise ValueError('Invalid native product crop review bounds')
        if image_root is not None:
            path = Path(image_root) / by_id[review['figure_id']]['image']
            if hashlib.sha256(path.read_bytes()).hexdigest() != producer.get('received_image_sha256', producer['image_sha256']):
                raise ValueError('Invalid native product crop review image')
            with Image.open(path) as image:
                width, height = image.size
            x1, y1, x2, y2 = box
            expected_pixel = [max(0, int((x1-.02)*width)), max(0, int((y1-.02)*height)),
                              min(width, int((x2+.02)*width)), min(height, int((y2+.02)*height))]
            if pixel != expected_pixel:
                raise ValueError('Invalid native product crop review bounds')
    statuses = {'disagreement', 'abstained'} if flag_abstentions else {'disagreement'}
    expected = {x['figure_id']: _warning(x) for x in reviews if x.get('status') in statuses}
    for row in reactions:
        for product in row.get('products') or []:
            if not isinstance(product, dict):
                continue
            actual = product.get('native_product_crop_review')
            needed = expected.get(row.get('figure_id'))
            if needed and _label(product.get('label')) != needed['label']:
                needed = None
            if actual != needed:
                raise ValueError('Invalid native product crop review warning')
