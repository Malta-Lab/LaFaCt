from .ActAdd import ActAdd
from .CAA import CAA
from .GCAV import GCAV
from .ITI import ITI
from .BiPO import BiPO
from .Optim import VectorOptimization
from .base import load_model_and_tokenizer

METHODS = {
    "ActAdd": ActAdd,
    "CAA": CAA,
    "VectorOptimization": VectorOptimization,
    "GCAV": GCAV,
    "ITI": ITI,
    "BiPO": BiPO,
}
