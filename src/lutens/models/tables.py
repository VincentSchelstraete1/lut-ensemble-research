"""Turn a trained model into lookup tables and run it from them.

Every architecture here is, after training, a set of truth tables. The frozen library computes
them but dispatches on exact class names, which would silently skip new neuron types.
"""
from logicnets.nn import SparseLinearNeq_mask


def _layers(model):
    seen = set()
    for module in model.modules():
        if hasattr(module, 'calculate_truth_tables') and id(module) not in seen:
            seen.add(id(module))
            yield module


def use_tables(model):
    """Compute all tables and switch the model to table lookup. Outputs become integer codes."""
    model.eval()
    layers = list(_layers(model))
    if not layers:
        raise ValueError('No lookup-table layers found')
    for layer in layers:
        if isinstance(layer, SparseLinearNeq_mask):
            layer.calculate_truth_tables(model)
        else:
            layer.calculate_truth_tables()
    for layer in layers:
        # Only the very first layer still quantizes real-valued inputs.
        if layer is not layers[0]:
            layer.apply_input_quant = False
        layer.lut_inference()
    return model
