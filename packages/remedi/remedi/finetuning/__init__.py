"""Supervised fine-tuning of a pretrained Rem3Di encoder on benchmark datasets.

One fit trains one supervised unit of one dataset on one split column
(:mod:`remedi.finetuning.tasks`), with the encoder frozen (``head_only``),
adapted through low-rank adapters (``lora``, :mod:`remedi.finetuning.adapters`)
or trained as a whole (``full``). A run writes predictions in the benchmark
panel's format (:mod:`remedi_eval.predictions`); every reported score is
computed from them by ``remedi_eval``, never here.
"""
