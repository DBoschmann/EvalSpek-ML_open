from data_generation.models import available_model_types


DEFAULT_MODEL_TYPES = available_model_types()
DEFAULT_CONDITIONING_MODES = ("none", "metadata", "composition", "metadata_composition")
