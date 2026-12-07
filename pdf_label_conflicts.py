"""Flag possible label conflicts against figure text without changing extraction."""
import re
from unicodedata import normalize

_PAIR = re.compile(r'(?<![A-Za-z0-9])(?P<label>[1-9][0-9]{0,2}[a-z]{1,3})[ \t]*,[ \t]*(?P<value>[0-9]{1,3}(?:[.][0-9]+)?)[ \t]*%', re.I)
_YIELD = re.compile(r'^[ \t]*([0-9]{1,3}(?:[.][0-9]+)?)[ \t]*%[ \t]*$')
_LABEL = re.compile(r'^[1-9][0-9]{0,2}[a-z]{1,3}$', re.I)


def _one_insertion_or_deletion(first, second):
    if abs(len(first) - len(second)) != 1:
        return False
    short, long = sorted((first, second), key=len)
    return any(long[:index] + long[index + 1:] == short for index in range(len(long)))


def annotate_figure_label_conflicts(figure, rows):
    """Flag one-character label differences at the same printed percentage.

    The figure's box text may itself be incomplete or wrong. Results are review
    leads, never corrections or proof that a proposed alternative is correct.
    """
    text = normalize('NFKC', figure.get('box_text') or '')
    pairs = list(_PAIR.finditer(text))
    count = 0
    for row in rows:
        products = row.get('products') or []
        yields = [item for item in row.get('additional_info') or ()
                  if isinstance(item, dict) and item.get('role') == 'yield']
        if len(products) != 1 or not isinstance(products[0], dict) or len(yields) != 1:
            continue
        label = str(products[0].get('label') or '').strip()
        match = _YIELD.fullmatch(str(yields[0].get('text') or ''))
        if not _LABEL.fullmatch(label) or not match:
            continue
        value = float(match[1])
        # A separate exact label occurrence anywhere in the same source text
        # prevents interpreting a nearby similar label as a contradiction.
        if re.search(r'(?<![A-Za-z0-9])' + re.escape(label) + r'(?![A-Za-z0-9])', text, re.I):
            continue
        alternatives = []
        for pair in pairs:
            other = pair['label']
            if (float(pair['value']) == value and _one_insertion_or_deletion(label.lower(), other.lower())):
                alternatives.append({'label': other, 'quote': pair.group(0)})
        if alternatives and 'label_source_review' not in row:
            row['label_source_review'] = {
                'reason': 'possible_label_conflict_with_figure_box_text',
                'reported_label': label, 'reported_yield': match[1] + '%',
                'figure_id': figure.get('figure_id'), 'alternatives': alternatives,
                'status': 'source_review_required'}
            count += 1
    return count
