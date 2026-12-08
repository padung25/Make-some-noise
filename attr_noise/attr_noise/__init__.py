"""attr_noise: bộ sinh nhiễu thuộc tính (màu sắc, loại đồ, tay áo) độc lập với bộ dữ liệu, hỗ trợ cả vi và en.

    from attr_noise import AttributeNoise

    noiser = AttributeNoise.for_language("vi")
    noisy, edits = noiser.inject("Người phụ nữ mặc áo phông cộc tay màu trắng, quần bò xanh dương.", seed=0)

    noiser_en = AttributeNoise.for_language("en")
    noisy_en, edits_en = noiser_en.inject("A woman wearing a white t-shirt and dark blue jeans.", seed=0)
"""
from attr_noise.dataset import inject_dataset
from attr_noise.lexicon import Attribute, Lexicon
from attr_noise.noise import FAMILIES, AttributeNoise, Edit

__version__ = "1.0.0"
__all__ = ["Lexicon", "Attribute", "AttributeNoise", "Edit", "FAMILIES", "inject_dataset", "__version__"]
