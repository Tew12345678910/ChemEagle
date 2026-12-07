"""Bounded process isolation for SI drawing review; failed crops remain review gaps."""
import hashlib
import multiprocessing
import os
import signal
import time
from pathlib import Path


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _worker(connection, out_dir, device, verify_labels):
    os.setsid()
    try:
        from pdf_spectrum_review import make_spectrum_toolkit, recover_spectrum_drawings
        from rdkit.Chem import rdDepictor
        toolkit = make_spectrum_toolkit(device)
        rdDepictor.SetPreferCoordGen(False)
        connection.send({'status': 'ready'})
        while True:
            batch = connection.recv()
            if batch is None:
                return
            try:
                for entry in batch:
                    if _sha(entry['path']) != entry['sha256']:
                        raise ValueError('SI crop changed during review')
                rows = recover_spectrum_drawings([entry['figure'] for entry in batch], out_dir,
                                                 detector_device=device, verify_labels=verify_labels,
                                                 toolkit=toolkit)
                connection.send({'status': 'ok', 'observations': rows})
            except Exception as exc:
                connection.send({'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc)[:300]})
    except EOFError:
        return
    except BaseException as exc:
        try:
            connection.send({'status': 'startup_error', 'error_type': type(exc).__name__, 'error': str(exc)[:300]})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


def recover_bounded(figures, out_dir, *, detector_device=None, verify_labels=False,
                    batch_size=4, timeout_seconds=60, startup_timeout_seconds=120,
                    _worker_entry=_worker):
    """Return observations and explicit unresolved crops; never promote a candidate.

    Workers persist across successful batches. A timed-out or failed batch is
    retried in halves, and single failures are retained as source-review gaps.
    """
    from pdf_spectrum_review import is_spectrum_drawing_eligible
    if batch_size < 1 or timeout_seconds <= 0 or startup_timeout_seconds <= 0:
        raise ValueError('Invalid SI worker limits')
    entries = []
    for figure in figures:
        if not is_spectrum_drawing_eligible(figure):
            continue
        path = Path(out_dir) / figure['image']
        entries.append({'figure': figure, 'path': str(path.resolve()), 'sha256': _sha(path)})
    ctx = multiprocessing.get_context('spawn')
    process = connection = None
    startup_failure = None
    observations, unresolved, attempts = [], [], []

    def stop():
        nonlocal process, connection
        if process:
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    process.terminate()
                process.join(5)
                if process.is_alive():
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        process.kill()
                    process.join()
            else:
                process.join()
        if connection:
            connection.close()
        process = connection = None

    def ensure_worker():
        nonlocal process, connection, startup_failure
        if startup_failure:
            return startup_failure
        if process and process.is_alive():
            return None
        stop()
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_worker_entry, args=(child, str(out_dir), detector_device, verify_labels))
        process.start()
        child.close()
        connection = parent
        if not connection.poll(startup_timeout_seconds):
            stop()
            startup_failure = 'startup_timeout'
            return startup_failure
        try:
            message = connection.recv()
        except EOFError:
            stop()
            startup_failure = 'startup_error'
            return startup_failure
        if message.get('status') != 'ready':
            stop()
            startup_failure = 'startup_error'
            return startup_failure
        return None

    def attempt(batch):
        start = time.monotonic()
        status = ensure_worker()
        response = {}
        if not status:
            try:
                connection.send(batch)
                if not connection.poll(timeout_seconds):
                    status = 'timeout'
                else:
                    response = connection.recv()
                    status = response.get('status', 'invalid_response')
            except (BrokenPipeError, EOFError, OSError):
                status = 'worker_exited'
        attempts.append({'figure_ids': [x['figure']['figure_id'] for x in batch],
                         'status': status, 'seconds': time.monotonic() - start})
        if status == 'ok':
            observations.extend(response['observations'])
        else:
            stop()
            if status in {'startup_timeout', 'startup_error'}:
                unresolved.extend({'figure_id': entry['figure']['figure_id'],
                                   'doc': entry['figure']['doc'], 'page': entry['figure']['page'],
                                   'image_sha256': entry['sha256'], 'reason': status,
                                   'status': 'source_review_required'} for entry in batch)
            elif len(batch) > 1:
                mid = len(batch) // 2
                attempt(batch[:mid]); attempt(batch[mid:])
            else:
                unresolved.append({'figure_id': batch[0]['figure']['figure_id'],
                                   'doc': batch[0]['figure']['doc'], 'page': batch[0]['figure']['page'],
                                   'image_sha256': batch[0]['sha256'], 'reason': status,
                                   'status': 'source_review_required'})
    try:
        for start in range(0, len(entries), batch_size):
            attempt(entries[start:start + batch_size])
    finally:
        if process and process.is_alive():
            try:
                connection.send(None)
                process.join(10)
            except (BrokenPipeError, EOFError, OSError):
                pass
        stop()
    return observations, unresolved, attempts
