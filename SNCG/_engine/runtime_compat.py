"""API bridges for the explicitly approved existing 3090 dit environment.

No attack parameters, checkpoint tensors, or scientific denominators change.
"""
import inspect
import re
from pathlib import Path


def path_is_within(path, parent):
    try:
        Path(path).relative_to(Path(parent))
        return True
    except ValueError:
        return False


def load_checkpoint(torch_module, path):
    # torch 1.12 forwards unknown load keywords to pickle; weights_only must
    # therefore be omitted rather than sent as False on that existing version.
    parameters = inspect.signature(torch_module.load).parameters
    kwargs = {'map_location': 'cpu'}
    if 'weights_only' in parameters:
        kwargs['weights_only'] = False
    return torch_module.load(path, **kwargs)


def is_out_of_memory(error, torch_module):
    cls = getattr(torch_module.cuda, 'OutOfMemoryError', None)
    return ((cls is not None and isinstance(error, cls))
            or 'out of memory' in str(error).lower())


def retain_matching_swin_buffers(model, state, model_name, torch_module):
    """Retain old Swin checkpoint buffers that timm now marks nonpersistent.

    Only already-present, exactly equal relative-position indices and attention
    masks qualify. The tensor objects/values are not replaced or discarded;
    only their persistence registration changes before strict loading.
    """
    if model_name != 'swin_tiny_patch4_window7_224':
        return []
    patterns = (r'^layers\.\d+\.blocks\.\d+\.attn\.relative_position_index$',
                r'^layers\.\d+\.blocks\.\d+\.attn_mask$')
    expected = set(model.state_dict())
    buffers = dict(model.named_buffers())
    modules = dict(model.named_modules())
    checked = []
    for key in sorted(set(state) - expected):
        if not any(re.match(pattern, key) for pattern in patterns):
            continue  # All other unexpected keys still fail complete-key checks.
        if key not in buffers:
            raise ValueError('Swin checkpoint buffer is not an existing named buffer: ' + key)
        owner_path, local_name = key.rsplit('.', 1)
        owner = modules.get(owner_path)
        current = buffers[key]
        saved = state[key]
        if (owner is None or local_name not in owner._non_persistent_buffers_set
                or owner._buffers.get(local_name) is not current):
            raise ValueError('Swin buffer is not explicitly nonpersistent: ' + key)
        if (not torch_module.is_tensor(saved) or saved.shape != current.shape
                or saved.dtype != current.dtype
                or not torch_module.equal(saved.detach().cpu(), current.detach().cpu())):
            raise ValueError('Swin checkpoint/generated buffer mismatch: ' + key)
        checked.append((owner, local_name, key, current))
    result = []
    for owner, local_name, key, current in checked:
        owner._non_persistent_buffers_set.remove(local_name)
        result.append({'name': key, 'shape': list(current.shape),
                       'dtype': str(current.dtype), 'torch_equal': True,
                       'originally_nonpersistent': True, 'retained_persistently': True})
    return result


def adapt_checkpoint_keys(state, expected_keys, model_name):
    """Rename only the documented inverse of the original timm key mapping.

    A complete key-set equality is mandatory; no missing tensors are synthesized
    and no unexpected tensors are discarded. load_state_dict remains strict.
    """
    expected_keys = set(expected_keys)
    if set(state) == expected_keys:
        return state, {}
    if model_name not in ('swin_tiny_patch4_window7_224', 'pit_b_224'):
        return state, {}
    converted = {}
    renamed = {}
    for key, value in state.items():
        new = key
        if model_name == 'swin_tiny_patch4_window7_224':
            match = re.match(r'^layers\.(\d+)\.downsample\.', key)
            if match:
                new = 'layers.' + str(int(match.group(1)) + 1) + key[match.end(1):]
            if new.startswith('head.') and not new.startswith('head.fc.'):
                new = 'head.fc.' + new[len('head.'):]
        elif model_name == 'pit_b_224':
            match = re.match(r'^transformers\.(\d+)\.pool\.', key)
            if match:
                new = 'transformers.' + str(int(match.group(1)) + 1) + key[match.end(1):]
        if new in converted:
            raise ValueError('checkpoint key mapping collision: ' + new)
        converted[new] = value
        if new != key:
            renamed[key] = new
    if set(converted) != expected_keys:
        raise ValueError('documented timm key mapping does not match complete model keys: ' + model_name)
    return converted, renamed
