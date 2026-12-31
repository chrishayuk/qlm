# Learning a relationship

This page covers the default Foundation 1 learner. See [tokenization](tokenization.md) for the opt-in Foundation 2 lexical candidate, its separate graph schema and limits.

An observation is an ordered token occurrence in a line of a story. For each occurrence, a window contains that form and up to three successors in the same line. The learner can address any two distinct slots of the window. There are twelve supplied directed choices. The operation code is four times the source slot plus the destination slot.

The first 60 stories fix the output alphabet and supply initial evidence. The following 12 select an address and a weight against a word-frequency reference. Eight check that same choice on separate labels. The reference uses all training occurrences from the initial 60 stories and the already observed prefix of this story, including earlier lines. It resets at each story. Unknown outputs share a single bucket. Add 0.1 to every bucket, then normalize to obtain the reference probability `p`. If the addressed observations assign relative frequency `r` to the target, the gain in bits is `log2(1 - w + w*r/p)`. No matching observations contribute zero. The discovery weight belongs to this qualification test. Subsequent allocation is fit separately. Admission requires more than six discovery bits and positive check gain. A run without a qualified first address is refused.

The final 20 stories for runs below 200, otherwise the final 100, form the allocation and extension panel. It splits 60/40 in order. The allocator tests local inclusion, input pooling, three background weights and nine interpolation choices. It retains the simple initial allocation when qualification fails.

A joint candidate extends the final-word computation with a second earlier address. Both must land on the same occurrence. The search tries both remaining lags and all twelve directions. A qualified pair becomes the parent of twelve possible third-address extensions. Qualification requires more than 12 discovery bits and positive check gain. The checks are shared across these decisions. Only additional held-out stories measure generalization.

The 10k run chose source slot zero to destinations one, two and three, using prompt lags one, two and three respectively. The model learned this choice within a supplied family. Neither an unrestricted program search nor general linguistic reasoning has been demonstrated.
