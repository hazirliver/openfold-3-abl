# ruff: noqa: E501
"""Snapshot reference and working-tree OpenFold3 code. Submit only with --submit."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path
from shutil import copy, copyfile, copytree

if __package__:
    from scripts.openbind.profiling.nsys_panel import CASES
else:
    from nsys_panel import CASES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569"
EXPERIMENTS = {
    "prefetch-4": "openfold3/core/data/framework/data_module.py",
    "prefetch-8": "openfold3/core/data/framework/data_module.py",
    "prefetch-12": "openfold3/core/data/framework/data_module.py",
    "pack-perms": "openfold3/core/data/framework/data_module.py",
    "group-index": "openfold3/core/utils/permutation_alignment.py",
    "packed-qkv": "openfold3/core/model/layers/triangular_attention.py",
    "hybrid-attn": "openfold3/core/model/heads/prediction_heads.py",
    "bias-copy": "openfold3/core/model/primitives/attention.py",
    "bias-sdpa": "openfold3/core/model/primitives/attention.py",
    "pair-norm": "openfold3/core/model/latent/base_blocks.py",
    "pair-bf16": "openfold3/core/model/latent/base_blocks.py",
    "pair-grad": "openfold3/core/model/latent/base_blocks.py",
    "loss-reuse": "openfold3/core/loss/diffusion.py",
    "loss-compile": "openfold3/core/loss/diffusion.py",
    "stack-compile": "openfold3/core/loss/diffusion.py",
    "rollout-bias": "openfold3/core/model/structure/diffusion_module.py",
    "rollout-graph": "openfold3/core/model/structure/diffusion_module.py",
    "grad-runs": "openfold3/core/utils/grad_manager.py",
    "grad-foreach": "openfold3/core/utils/grad_manager.py",
    "ckpt-suffix": "openfold3/core/model/latent/pairformer.py",
    "ema-foreach": "openfold3/core/utils/exponential_moving_average.py",
    "msa-parallel": "openfold3/core/data/io/sequence/msa.py",
    "msa-readinto": "openfold3/core/data/io/sequence/msa.py",
}
LOOP_PATCHES = ("grad-foreach", "grad-runs", "ema-foreach")
CLIP_CALL = "openfold3.core.utils.grad_manager:PerSampleGradManager._foreach_rescale"
GROUPS = {
    "grad-loop": LOOP_PATCHES,
    "stack-loop": LOOP_PATCHES,
    "graph-loop": (*LOOP_PATCHES, "rollout-graph"),
    "pack-readinto": ("pack-perms", "msa-readinto"),
}
PREFETCH_PAIRS = {4: "prefetch-8", 8: "prefetch-12"}
READER_SHA256 = "0c10d003debbbba6133b6b265cb119961cd94563b925a6bd37acd9bb41ef6798"
HYBRID_SHA256 = "3f686302843264e2e94c40a69512db04bcc3c2e31a8e08aa9ebb59c77e52b572"
NORM_SHA256 = "90318dc7720bebb98a86ec56e4c425090e506ce16a83a672e2220610e704653a"
NORM_CALL = "openfold3.core.model.latent.base_blocks:_PairLayerNorm._fused"
DIRECT_CALL = "openfold3.core.model.latent.base_blocks:_PairLayerNorm._direct"
DIRECT_SHA256 = "199808ca39f00dfc8b15c32b65bf154ee0a8d84cd3916ba10460af82d849acd2"
GRAD_SHA256 = "7f2e0adcfc7471e588d3d8a4e6899c3f69a07528f3610709373f3188fd484ec8"
GRAD_CALL = "openfold3.core.model.latent.base_blocks:_PairLayerNorm._grad"
BF16_CALLS = {"pair-bf16": DIRECT_CALL, "pair-grad": GRAD_CALL}
NORM_EXPERIMENTS = ("pair-norm", *BF16_CALLS)
STACK_TRIALS = ("stack-compile", "stack-loop")
KERNEL_WINDOW_SHA256 = (
    "57d1b28dd7476e000512c2a87deb8608990bc66e1a3cab7c431eeebcaa87c6d9"
)
PREFIX_RECEIVER_SHA256 = (
    "ec48e9e09e294781dd68d204b86a8dae23b9cec901ebadfbab1a80602814fdf8"
)
RECEIVER_SHA256 = "b617508b440cfcfc758daf317c30ddeb7f8cf58dd5ef714573f2504f794ec725"
RECEIVE_RANK_SHA256 = "08cf241d1fe1fbb061afddf60c99ac39268a2755d571defe0d85b4ee903ebc3f"
ZIP_RECEIVER_SHA256 = "e087f359222f012eafee5f4d3aef6ac4e8d52786c3d9acf13bf726e67d289552"
ZIP_RECEIVE_RANK_SHA256 = (
    "42270b36e94333bcd91b2238e01621cea2449e720bd021700e7b5deeb9d1cfee"
)
ZIP_INDEX_RANK_SHA256 = (
    "bef329eec00a7890e7a373555cbefc8f7d9611a6a6d089916c5f189733a9094d"
)
ZIP_INDEX_RECEIVER_RANK_SHA256 = (
    "5f8f5cc4f4d14efda5f32020c596c6dc7ee4f5d23633ec67d7f2d53a3b16f46c"
)
TRAINER_GC_SHA256 = "cbe9b97eb47e59a7e59c255ac7c1a4c2906362879e708c22a31beaa48a106b80"
ZIP_GC_RANK_SHA256 = "742fa7cff543b2c8375490c365477770932209e62ca2b88041b6fc0a665a2b44"
GC_SCHEDULE = "0ee76e2d3e6f2032391da5caf4f89d39f773b1d21937a0266b42453254a2716a"
GC_SCHEDULE_RANK = "39259ccec8d277af85e66c038c1a6020e2bcdd13540239aedb096778fe06caff"
GC_COUNTS = "385ad5099a19ee527fc2f8ac5e3b7088796f0084abe8408102d57c0d44a43729"
ZIP_SUFFIX_GC_RANK_SHA256 = (
    "229abe34f781d95255baf1b35343636ef909834a7a6726d887e445823e6ce9b6"
)
ZIP_PHASE_CLOCK_SHA256 = (
    "87e2016a8638ba6e60e22845a523d5e73954bca765ee47bbdaad706ad2577321"
)
ZIP_SUFFIX_RECEIVER_RANK_SHA256 = (
    "d2e9eb0a5328af11ec5e8c9982768ee69080f83dec84b4a1efd3358ac7339c39"
)
ZIP_SUFFIX_RANK_SHA256 = (
    "c01f44c7a2a31e3caf550453486755b51bd5e75247c9eaf9b1baaf1e28223416"
)
ZIP_NORM_RANK_SHA256 = (
    "6f6da9135554eca427453708d242ca2574f371c39c7bd6033a668f6bde0332fb"
)
BIAS_TRIALS = ("bias-copy", "bias-sdpa")
HYBRID_TRIALS = (*NORM_EXPERIMENTS, *BIAS_TRIALS, *STACK_TRIALS)
CHUNK_TRIALS = ("loss-compile", *STACK_TRIALS)
LOOP_CHUNK_SOURCE = "d821a0c217e995419b84e6f5344b6918606acb927acc4530021649bc628d26d8"
LOOP_STACK_HOOKS = "1307bb5334ef9cd1051da21340f8766d15207f76989aefb186f6db9cc4ff5cf1"
LOOP_SCREEN_CONTROL = "614a1f4940f55f14f5c79b85b9411078a78704d0bf73201f5c51da168dcc7587"
LOOP_SCREEN_CORE = "cb94303222fd4cca39c5df7829335c1f78e20e38eb843657cbde07e6759fc7f6"
LOOP_SCREEN_PATCH = "ff605c568d632ac4a2b252d556c36c45244bb19ac41d7f96b169da5fffef52fe"
CHUNK_BASE = "892c4f53e3dff5e7824d390c696f33baa2a30221357fe5ee05696d7f40731f04"
STACK_NORM = "80a9399f6eff521f209ecf4fb0acc85dc647dc38b51278c6b149407ac0e3e019"
STACK_HOOKS = "f3ceba50ab57c27cd6038bebcc1f7f89b309b2b616bddc7235dfe2b848c61f8d"
BIAS_CALL = "openfold3.core.model.primitives.attention:_contiguous_shared_bias"
BIAS_BASE = "30fe5433982ee73e3d7ce5341fa6b510b1ea332dbde072d56129632cc53f0746"
BIAS_COPY = "a7f49662bad77a5d68d796f6c9bc75254ccc7286620bb1fd03d96265fcb094f9"
BIAS_OBSERVER = "92924896943c1c166a89f2f34e93bd52b33fa06638dafef70a0f1e09b6c06df8"
SDPA_CALL = "openfold3.core.model.primitives.attention:_shared_sdpa"
SDPA_SOURCE = "87a5c5e1ac5607333ef0562e7206252b3c81628e7c37c0d1b6a6a37f8e64e846"
SDPA_OBSERVER = "24f3074de11cf58a5ed194e729112c1e0a72d08162c96a9e0989d6fb263b2cef"
SDPA_UPSTREAM = "aef1fb0b0a45d9adef6b119d75df64790d69cabdb482c8dea0b2181f45ee5771"
BIAS_ROUTES = {
    "bias-copy": (BIAS_CALL, BIAS_COPY, BIAS_OBSERVER),
    "bias-sdpa": (SDPA_CALL, SDPA_SOURCE, SDPA_OBSERVER),
}
NORM_REFERENCES = {640: (8049, 8057), 768: (8050, 8058)}
CHUNK_CALL = "openfold3.core.loss.diffusion:_compiled_lddt_chunk"
PREP_CALL = "openfold3.core.loss.diffusion:_prepare_lddt_reuse"
CHUNK_SHA256 = "bae038354b28c60665db05b9114dff9c89197fc9457106cd9c8344280870a210"
CHUNK_HOOKS = "fe694020a13e0e08a8e6850864bfec27c0d8d93268b0f9deb221522d14b3828b"
CHUNK_SOURCE = "353ffa2d75cfdb83dfc295437307f7b8dfe63d65d163f07470496a1daa8f2c8e"
# The 16-rank control lives in its original campaign, outside the pilot runs.
GRAPH_REFERENCE = "profiling/repeat-7RN9v6JV/candidate/runs/compare-cueq-384-9007"
GRAPH_PROBE_REFERENCE = "profiling/repeat-FRtDK63Q/candidate/runs/compare-cueq-384-9174"
PHASE_PROBE_REFERENCE = (
    "profiling/repeat-T5pUsjOY/candidate/runs/compare-turbo-768-9310"
)
PHASE_CORE = "5f35067e12feffe1d8c22815502890ec3f8689eb3f919dd5c69f0945163bd925"
BMM_OBSERVER = "f662c096f68d036117065b27e18d7e1c344e64b7947754a5dacf4b6271da5594"
BMM_PACK = "69342e9bd85f2faf0be8d65dc78bf6456162c88f82b84f17d8df6cd9d0408620"
BMM_TRIAL = "f9d53131c70ea55e26175acd33596e912db006da51abcc9d5d5dd598d1048dd8"
BMM_FAST = "6ec71783afd70ceca5e606ac634a3b3af33db891e49c26fa8707d45d814e76e4"
BMM_RANK = "38b910823e7430ae3557bcc1e4ebf5f5c56edee913d08122cb057a1e30d1a06a"
BMM_KEYS = ("candidate-stock", "candidate-pack")
RESIDUAL_FAST = "bb00ba4e0cbd5e0704df12921b252ac2e97de859ca4f1033e329e4a42f03f6a1"
RESIDUAL_KEYS = ("candidate-plain", "candidate-fused")
GATE_FAST = "f17d2ad952c916132f04fd9480129254ef45a69dcd08a66df0f3e33bf11bceb5"
GATE_RANK = "1f07edf1d8e669765121fc32803c8ea3a4d8605c45861e31739ddeaf720932cd"
GATE_KEYS = ("candidate-unfused", "candidate-gated")
GATE_KERNEL = "fe50c9c6601b002f84cdad136280c85467440de1f6c72079768d317e99b39a49"
ADDS_CONTROL = "8be86727f0e62c0ff96265aecf4573ce4db0fd8146869bf39c5956e679bf27c6"
HEAD_HELPERS = {
    "head_verifier": (
        "verify_head_projection.py",
        "489b097fa29f05d40462235d06a82a737f1e4fddc2b5d103c7985f15804c28f1",
    ),
    "head_eligibility": (
        "head_eligibility.py",
        "77f6d7dc0b79ebfd4641358cf0ff79b4d8a9e36152755562127b23a26a36bacc",
    ),
    "head_kernel": (
        "head_projection.py",
        "348fbdb4a58cfab7e2a779499c95350b5490f721ecfabb05f259f29eb71c10b1",
    ),
    "head_device": ("gate_bf16.py", GATE_KERNEL),
}
HEAD_JOINT = {
    "head_joint": (
        "verify_head_joint.py",
        "dd92dddbf366b582962642acce5f442119b26c02173a437b02224fb2d79f24b0",
    ),
    "head_replay": (
        "head_joint_replay.py",
        "f0d8412a3db43a2f44e928f3612b692db82194d7218cfc7c91ffc5df62f9df5c",
    ),
}
ADDS_HELPERS = {
    "adds_verifier": (
        "verify_bias_adds.py",
        "66b8f9bb687bfb4a79798ee3ed221c3aa1cd48bf35751d270b23ed3c14b719ac",
    ),
    "adds_kernel": (
        "check_bias_adds.py",
        "cc7b2672a703f3e3b841c84d4d001a47d330928c7ef5815915689c42c48aef5c",
    ),
    "adds_layout": (
        "check_bias_layout.py",
        "0850bfd65eff2e6fbce3b1ef6e39a9d6e9d2405abde45b3e41b4925a2f008023",
    ),
}
GATE_TRIAL = "38d3a408c0dda7ef3a19a2bc3a97f862b361d33fbe6b63335d0c314501c7b954"
GATE_OBSERVER = "d156ba2f414c8c53976fa6973b12d46230f9cef5a2dd5cc438756af3af39893d"
SLOT_OBSERVER = "d8f9b89a5466c576d2cf0398696bb56516be342a9569f10ce8507a18fbfcf78b"
AUX_QUEUE_SHA256 = "80ce8d318ff82a0605bc37659a3125f9bd32d1bb7fecb71afd17e0a60b09894e"
AUX_OVERLAP_SHA256 = "0277e463df39ece05727549ae7cb075552dcbe136da05b569b0cce4e359e980e"
SLOT_INPUTS = "abddbbcb1391a059bc8434fb556b1840c1637a4b184cd809d4e3fb8db08d535f"
SLOT_COLLECTIVES = "e9eae467f0d2b6bacc040f2d5d0b307b702f59941f6425ce0dc6605e72524d65"
RESIDUAL_BF16 = "ca95484ff25b91b2d3f1e557dbc69002fd0db4c79e2c76afc39d754bf32253c3"
RESIDUAL_TRIAL = "3a92fc3e27786f04192d61c8edf1f717625bfa4e3a85c90ec247275c74eb1128"
STACK_PLACEMENT_PATCH = (
    "d7c4ce789273bcee881b15895ed573fd3b8ee79ee81c6c818dd7cd9ad32b5fdd"
)
# Original stack control, then the compiled candidate plus the three optimizer
# overlays from the grad-loop smoke. No reader or rollout changes on either side.
STACK_CONTROL_CORE = "4d0522c20049facab515c8c5e4cb4f0be8bf25e0518e4e03cff6a964bd9be98a"
# Reuse the exact group-index patch and verifier from job 9157. The combined
# candidate delta also contains the compiled loss from the 768-token stack.
INDEX_CALL = "openfold3.core.utils.permutation_alignment:_split_ordered_groups"
INDEX_PATCH = "aebdf9908185e041538af94b38ccaf02823de81912fb93cebb10aca023a9a025"
INDEX_VERIFIER = "868c1c54f3826b41ca6272cfb74592cb1ce026f7f1baf020001aa3735df5d204"
STACK_INDEX_CORE = "bea45c467766b812223ce93e15eb880077d163514c5b670cf42594a3ca1ecd40"
STACK_INDEX_PATCH = "c0488c2e099cda584377edf09a71ed98b59123cb21f43fa706438aef072cffa7"
INDEX_FILES = [
    "7f51dea4f3ce3aad9d4886783782f2e7986b58019325dda5e7d5f586e0639935",
    "0f31d78e43895eb479fd143c34df2c6f763dd6e5b89e62549abcef17db32b822",
]
STACK_LOOP_CORE = "43964b46b3040562d82a27e51bc206eaabfb16dbccedbc784f8365bdff389f71"
STACK_LOOP_PATCH = "fc5e0f55d989213be3952d316861bf0ea629ee31aea866fd20d460e8436182bb"
STACK_LOOP_CHANGES = {
    EXPERIMENTS["grad-runs"]: [
        "03b9f887b203a9841a248346bfd4bf80e58d716dc4d8389b7c955cb6c484aeca",
        "3083da944b694a7e57bce7494cd4b043d2357b9a0491204cd9c9c326559d8223",
    ],
    EXPERIMENTS["ema-foreach"]: [
        "5071a0095a5b6901c2f8e51349a4ab4c82e3b7875b881434a783de9005f24137",
        "726c30ff5af77e634ef9b7e3e750b9de9b76670da23dea906e6ae956ad3ac817",
    ],
}
GRAPH_REFERENCE_SHA256 = (
    "a9fef1ef6237f4d913bcf6d2880b9309cc2954fd87268763a42d0b24e483b372"
)
# The worker collator and the queue setting share a file. Pin the two
# complete post-patch sources for this comparison, including the depth.
PACKED_LOADERS = (
    "96204dad38a73e7c0cd18be4b0256179034105ae756aac1eaa01665fc8486981",
    "e9d87525390f56748dbb2bf0ad3e80f717c5dc60b9e8290749645241499b066b",
)
READER_LOADERS = {
    8: PACKED_LOADERS[0],
    12: "2586dec24194718e6a51efa42bff5d00a7dd680873e930cfa43bc7f4b17ababc",
}
TOOLS = (
    "suite.py",
    "training.py",
    "monitor.py",
    "observations.py",
    "verify_observations.py",
    "audit_raw.py",
    "diagnostics.py",
    "gpu_extract.py",
    "quality.py",
    "quality.sbatch",
    "rank.sh",
    "launch.sh",
    "trace_rank.py",
    "trainer_gc.py",
    "timeline.py",
    "verify_grad_runs.py",
    "verify_grad_foreach.py",
    "verify_group_index.py",
    "verify_ema.py",
    "verify_handoff.py",
    "verify_reduce_memory.py",
    "prefix.py",
    "nsys_extract.py",
    "nsys_report.py",
    "compare_runs.py",
    "graph_depth.py",
    "rerun.py",
    "nsys_panel.py",
)
PILOT = (
    "pilot.sbatch",
    "turbo.py",
    "pilot_rank.py",
    "dispatch.py",
    "metrics.py",
    "replay.py",
    "summarize.py",
    "verify_checkpoint.py",
    "check_audit.py",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_sdpa_upstream(plan):
    """Constrain the extra hooks to an isolated five-update observer."""
    expected = dict(
        experiment="bias-sdpa",
        case="candidate-smoke",
        jobs=[["candidate", "candidate-smoke", "markers"]],
        backend="turbo",
        candidate_backend="turbo",
        reference=BASE,
        candidate_head=BASE,
        crop=768,
        nodes=1,
        per_node=8,
        train_seed=42,
        shared_prefetch=8,
        turbo_runtime=8399,
        first=203,
        last=203,
        stop=205,
        expected_calls=[SDPA_CALL],
        bias_sdpa_sha256=SDPA_SOURCE,
        bias_observer_sha256=SDPA_OBSERVER,
        sdpa_upstream_sha256=SDPA_UPSTREAM,
        hybrid_sha256=HYBRID_SHA256,
    )
    if any(
        plan.get(k) != v or type(plan[k]) is not type(v) for k, v in expected.items()
    ) or any(
        plan.get(k)
        for k in ("matched_screen", "screen", "shared_readinto", "reduce_memory")
    ):
        raise ValueError("Unexpected upstream SDPA scope")


def sdpa_probe(plan):
    from scripts.openbind.profiling import verify_bias_sdpa

    if sha(Path(verify_bias_sdpa.__file__)) != SDPA_OBSERVER:
        raise ValueError("Unexpected SDPA observer")
    if "sdpa_upstream_sha256" not in plan:
        return verify_bias_sdpa
    validate_sdpa_upstream(plan)
    from scripts.openbind.profiling import verify_sdpa_upstream

    if sha(Path(verify_sdpa_upstream.__file__)) != SDPA_UPSTREAM:
        raise ValueError("Unexpected SDPA upstream observer")
    return verify_sdpa_upstream


def reader_depth(experiment, depth):
    """Only graph-loop can share the bounded reader at depth 12."""
    return depth == 8 or (experiment == "graph-loop" and depth == 12)


NORM384_PROBE_SHA = "e1a82d88d031196e6993624f800f848b07c2d48a5ae5dcc3094e7e3f6d1abb85"
NORM384_CORE = "8f21d4822efc79829df563df759fa30629de2c2e71e24d20ba897bb17ba4efcf"
NORM384_PATCH = "281bbf20dd7804ab540025d72f4ba8ee11cd74ed9e9393f37026262beb7fad70"


def validate_norm384(plan):
    """The bounded reader isolates the same device code as the wide reader."""
    if __package__:
        from scripts.openbind.profiling import graph_depth
    else:
        import graph_depth
    expected = dict(
        case="candidate-smoke",
        jobs=[["candidate", "candidate-smoke", "markers"]],
        experiment="graph-loop",
        name="graph-loop",
        backend="cueq",
        candidate_backend="cueq",
        reference=BASE,
        candidate_head=BASE,
        crop=384,
        nodes=1,
        per_node=8,
        train_seed=42,
        first=203,
        last=203,
        stop=205,
        rank=0,
        shared_readinto=True,
        shared_prefetch=12,
        turbo_runtime=8399,
        loader_sha256=READER_LOADERS[12],
        reader_sha256=READER_SHA256,
        norm384_probe_sha256=NORM384_PROBE_SHA,
        norm_sha256=NORM_SHA256,
        direct_sha256=DIRECT_SHA256,
        grad_sha256=GRAD_SHA256,
        expected_calls=[graph_depth.CLIP, graph_depth.GRAPH, NORM_CALL, GRAD_CALL],
        patch_sha256=NORM384_PATCH,
    )
    if (
        plan.keys() != expected.keys() | {"manifests", "changes", "launcher_sha256"}
        or any(
            plan[k] != v or type(plan[k]) is not type(v) for k, v in expected.items()
        )
        or plan["manifests"].get("candidate/core") != NORM384_CORE
        or plan["manifests"].get("candidate/helpers")
        != plan["manifests"].get("baseline/helpers")
        or set(plan["changes"])
        != {EXPERIMENTS[k] for k in (*GROUPS["graph-loop"], "pair-grad")}
    ):
        raise ValueError("Unexpected 384 graph-loop normalization smoke")


def validate_graph_prefix(plan):
    """Pin both 2×8 smoke configurations to the clean graph depth sources."""
    if __package__:
        from scripts.openbind.profiling import graph_depth
    else:
        import graph_depth

    expected = dict(
        case="candidate-smoke",
        jobs=[["candidate", "candidate-smoke", "markers"]],
        experiment="graph-loop",
        backend="cueq",
        candidate_backend="cueq",
        reference=BASE,
        candidate_head=BASE,
        crop=384,
        nodes=2,
        per_node=8,
        train_seed=42,
        parent_job=8433,
        audit_job=8431,
        graph_reference=GRAPH_REFERENCE,
        turbo_runtime=8399,
        shared_readinto=True,
        reader_sha256=READER_SHA256,
        first=203,
        last=203,
        stop=205,
    )
    depth = plan.get("shared_prefetch")
    if (
        any(plan.get(k) != v for k, v in expected.items())
        or depth not in READER_LOADERS
        or plan.get("loader_sha256") != READER_LOADERS[depth]
        or plan.get("shared_readinto") is not True
        or plan.get("expected_calls") != [graph_depth.CLIP, graph_depth.GRAPH]
        or plan.get("manifests", {}).get("candidate/core")
        != graph_depth.CORE["baseline" if depth == 8 else "candidate"]
        or any(
            plan.get(k)
            for k in ("profiles", "expandable", "observe", "shared_graph_loop")
        )
    ):
        raise ValueError("Unexpected 2×8 graph-loop smoke plan")


def validate_graph_probe(plan):
    """One candidate capture, padded by one update on each side of 233–237."""
    if __package__:
        from scripts.openbind.profiling import graph_depth
    else:
        import graph_depth

    expected = dict(
        case="candidate-nsys",
        jobs=[["candidate", "candidate-nsys", "nsys"]],
        experiment="graph-loop",
        backend="cueq",
        candidate_backend="cueq",
        reference=BASE,
        candidate_head=BASE,
        crop=384,
        nodes=1,
        per_node=8,
        train_seed=42,
        turbo_runtime=8399,
        shared_readinto=True,
        reader_sha256=READER_SHA256,
        shared_prefetch=8,
        loader_sha256=READER_LOADERS[8],
        expected_calls=[graph_depth.CLIP, graph_depth.GRAPH],
        graph_probe_reference=GRAPH_PROBE_REFERENCE,
        cuda_graph_trace="node",
        rank=0,
        first=233,
        last=237,
        stop=244,
    )
    if (
        any(
            type(plan.get(k)) is not type(v) or plan[k] != v
            for k, v in expected.items()
        )
        or plan.get("manifests", {}).get("candidate/core")
        != graph_depth.CORE["baseline"]
        or any(
            k in plan
            for k in (
                "profiles",
                "observe",
                "expandable",
                "shared_graph_loop",
                "pairs",
                "seeds",
                "arms",
                "compile_triangles",
                "parent_job",
                "audit_job",
            )
        )
    ):
        raise ValueError("Unexpected 1×8 graph-loop Nsight probe")


def validate_phase_probe(plan):
    """Permit only an eight-rank observed prefix of the 9310 candidate."""
    _validate_stack_probe(plan, loop=False)


def validate_stack_loop(plan):
    """Permit only five smoke updates with the three exact optimizer patches."""
    _validate_stack_probe(plan, loop=True)


def validate_stack_index(plan):
    """Accept only the original 1×8 compiled smoke with ordered indexing."""
    _validate_stack_probe(plan, loop=False, index=True)


def validate_stack_screen(plan):
    """One clean matched optimizer comparison with common compiled loss."""
    _validate_stack_probe(plan, loop=False, screen=True)


def validate_stack_placement(plan):
    """One full 2×4 continuation of the compiled 9310 candidate."""
    _validate_stack_probe(plan, loop=False, placement=True)


def validate_receiver_pair(plan):
    """Two complete 1×8 continuations differing only in background receipt."""
    _validate_stack_probe(
        plan, loop=plan.get("receiver_loop") is True, receiver_pair=True
    )


def validate_stack16(plan):
    """One 2×8 smoke or continuation on the independently audited 768 draws."""
    _validate_stack_probe(plan, loop=False, scale=True)


def validate_bmm_probe(plan):
    """Check one rank-zero layout diagnostic on the unmodified 9310 stack."""
    _validate_stack_probe(plan, loop=False, bmm=True)


def validate_head(plan):
    """Only the compiled 768 five-update smoke can check live projections."""
    _validate_stack_probe(plan, loop=False, head_check=True)


def head_helpers(joint):
    return HEAD_HELPERS | HEAD_JOINT if joint else HEAD_HELPERS


def head_files(tools, joint=False):
    files = []
    for name, digest in head_helpers(joint).values():
        path = tools / name
        if not path.is_file() or path.is_symlink() or sha(path) != digest:
            raise ValueError("Changed projection verifier or implementation")
        files.append(path)
    return files


def validate_adds(plan):
    """One five-step derivative comparison using the unchanged 9310 training path."""
    _validate_stack_probe(plan, loop=False, adds_check=True)


def adds_helpers(control):
    if not control:
        return ADDS_HELPERS
    return ADDS_HELPERS | {"adds_control": ("verify_adds_control.py", ADDS_CONTROL)}


def adds_files(tools, control=False):
    files = []
    for name, digest in adds_helpers(control).values():
        path = tools / name
        if not path.is_file() or path.is_symlink() or sha(path) != digest:
            raise ValueError("Changed ordered addition proof")
        files.append(path)
    return files


def validate_gate_trial(plan):
    """Only the synchronized five-step comparison with both GPU proofs."""
    _validate_stack_probe(plan, loop=False, gate=True, gate_parity=True)


def check_gate_trial_files(tools):
    if (
        sha(tools / "gate_trial.py") != GATE_TRIAL
        or sha(tools / "gate_bf16.py") != GATE_KERNEL
        or (tools / "gate_observer.py").exists()
        or (tools / "gate_fast.py").exists()
    ):
        raise ValueError("Unexpected gate comparison helpers")


def validate_gate_probe(plan):
    """Check a five-update layout observation for the large BF16 gates."""
    _validate_stack_probe(plan, loop=False, gate=True)


TPF_JOINT_FILES = [
    "hopper_checks.py",
    "tpf_tune_sr.py",
    "tpf_tune_banks.py",
    "tpf_tune_stats.py",
    "tpf_replay_cache.py",
    "tpf_pv_variant.py",
    "tpf_pv.py",
    "tpf_dkv_variant.py",
    "tpf_dkv.py",
    "tpf_dkv_stats.py",
    "tpf_joint.py",
    "tpf_joint_build.py",
    "tpf_joint_route.py",
]
TPF_JOINT_BUNDLE = "29fa8ce8b9422ee3aa5119f5b8f3257dd0887e3648c7ad4ed5279c0098e59b2e"
# Raw instructions in all 84 forward and 80 backward sections, measured twice
# in calibration 9556. Only the anonymous namespace tags vary between builds.
TPF_JOINT_TEXT = {
    "forward": "303f7585d66b8cac37f076e978adc3dfec61c4ef3e61a7410e72063489075ff6",
    "backward": "9ddec9c1a5e04feaef85344060de03155969e632e0be06fdae561d405d25cfaa",
}


def tpf_joint_files(folder):
    """Bind both the scratch compiler and live hooks to the approved sources."""
    files = [folder / name for name in TPF_JOINT_FILES]
    index = "".join(f"{sha(f)}  {f.name}\n" for f in files)
    if hashlib.sha256(index.encode()).hexdigest() != TPF_JOINT_BUNDLE:
        raise ValueError("Changed live attention diagnostic")
    if (
        set(TPF_JOINT_TEXT) != {"forward", "backward"}
        or len(set(TPF_JOINT_TEXT.values())) != 2
        or not all(re.fullmatch("[0-9a-f]{64}", v) for v in TPF_JOINT_TEXT.values())
    ):
        raise ValueError("Missing verified executable sections")
    return files


def validate_tpf_joint(plan):
    """Observe only, with the original implementation providing every result."""
    _validate_stack_probe(plan, loop=False, joint=True)
    tpf_joint_files(HERE)


def aux_overlap_file(folder):
    trial = Path(folder) / "verify_aux_overlap.py"
    if trial.is_symlink() or not trial.is_file() or sha(trial) != AUX_OVERLAP_SHA256:
        raise ValueError("Changed auxiliary overlap probe")
    return trial


def validate_aux_overlap(plan):
    """Restrict side-stream replay to the five-step compiled smoke."""
    _validate_stack_probe(plan, loop=False, overlap=True)
    aux_overlap_file(HERE)


def validate_slot_probe(plan):
    """Check a five-update HBM observation on the otherwise unchanged 9310 path."""
    _validate_stack_probe(plan, loop=False, slots=True)


def validate_residual_probe(plan):
    """Check the isolated five-update BF16 residual trial on the 9310 stack."""
    _validate_stack_probe(plan, loop=False, residual=True)


def validate_bmm_pair(plan):
    """One stock and one packed continuation of the identical compiled stack."""
    _validate_stack_probe(plan, loop=False, packing=True)


def validate_residual_pair(plan):
    """One clean plain and one fused residual continuation of the 9310 stack."""
    _validate_stack_probe(plan, loop=False, fusion=True)


def validate_gate_pair(plan):
    """Time the same 9310 stack with and without the verified gate implementation."""
    _validate_stack_probe(plan, loop=False, gating=True)


def gate_files():
    return {
        "gate_trial_sha256": ("gate_trial.py", GATE_TRIAL),
        "gate_kernel_sha256": ("gate_bf16.py", GATE_KERNEL),
        "gate_fast_sha256": ("gate_fast.py", GATE_FAST),
        "gate_rank_sha256": ("gate_rank.py", GATE_RANK),
        "resources_sha256": ("queue_thread.py", RECEIVER_SHA256),
    }


def check_gate_files(tools):
    for filename, digest in gate_files().values():
        if sha(tools / filename) != digest:
            raise ValueError("Changed gate comparison helper")


def residual_files():
    return {
        "residual_trial_sha256": ("residual_trial.py", RESIDUAL_TRIAL),
        "residual_bf16_sha256": ("residual_bf16.py", RESIDUAL_BF16),
        "residual_fast_sha256": ("residual_fast.py", RESIDUAL_FAST),
        "resources_sha256": ("queue_thread.py", RECEIVER_SHA256),
    }


def check_residual_files(tools):
    for filename, digest in residual_files().values():
        if sha(tools / filename) != digest:
            raise ValueError("Changed residual comparison helper")


def bmm_files():
    return {
        "bmm_observer_sha256": ("bmm_observer.py", BMM_OBSERVER),
        "bmm_trial_sha256": ("bmm_pack_trial.py", BMM_TRIAL),
        "bmm_pack_sha256": ("check_bmm_pack.py", BMM_PACK),
        "bmm_fast_sha256": ("bmm_pack_fast.py", BMM_FAST),
        "bmm_rank_sha256": ("bmm_rank.py", BMM_RANK),
        "resources_sha256": ("queue_thread.py", RECEIVER_SHA256),
    }


def check_bmm_files(tools):
    for filename, digest in bmm_files().values():
        if not digest or sha(tools / filename) != digest:
            raise ValueError("Changed BMM helper")


def _validate_stack_probe(
    plan,
    *,
    loop,
    screen=False,
    placement=False,
    receiver_pair=False,
    scale=False,
    bmm=False,
    packing=False,
    gating=False,
    fusion=False,
    residual=False,
    adds_check=False,
    head_check=False,
    gate_parity=False,
    gate=False,
    joint=False,
    overlap=False,
    slots=False,
    index=False,
):
    expected = dict(
        case="candidate-phases",
        jobs=[["candidate", "candidate-phases", "markers"]],
        experiment="stack-compile",
        name="stack-compile",
        backend="turbo",
        candidate_backend="turbo",
        reference=BASE,
        candidate_head=BASE,
        crop=768,
        nodes=1,
        per_node=8,
        train_seed=42,
        turbo_runtime=8399,
        shared_prefetch=8,
        loader_sha256=READER_LOADERS[8],
        hybrid_sha256=HYBRID_SHA256,
        stack_norm_sha256=STACK_NORM,
        norm_sha256=NORM_SHA256,
        direct_sha256=DIRECT_SHA256,
        grad_sha256=GRAD_SHA256,
        chunk_sha256=CHUNK_SHA256,
        chunk_dispatch_sha256=STACK_HOOKS,
        changes={EXPERIMENTS["stack-compile"]: [CHUNK_BASE, CHUNK_SOURCE]},
        expected_calls=[PREP_CALL, CHUNK_CALL],
        phase_probe_reference=PHASE_PROBE_REFERENCE,
        observe=1,
        rank=0,
        first=233,
        last=237,
        stop=244,
    )
    core = STACK_LOOP_CORE if loop else PHASE_CORE
    if any((bmm, residual, gate, slots, joint, overlap, index, adds_check, head_check)):
        del expected["observe"], expected["phase_probe_reference"]
        expected.update(
            case="candidate-smoke",
            jobs=[["candidate", "candidate-smoke", "markers"]],
            first=203,
            last=203,
            stop=205,
            patch_sha256=STACK_PLACEMENT_PATCH,
        )
        if index:
            core = STACK_INDEX_CORE
            expected.update(
                stack_index_check=True,
                index_verifier_sha256=INDEX_VERIFIER,
                index_patch_sha256=INDEX_PATCH,
                patch_sha256=STACK_INDEX_PATCH,
            )
            expected["changes"][EXPERIMENTS["group-index"]] = INDEX_FILES
            expected["expected_calls"].append(INDEX_CALL)
        elif head_check:
            files = head_helpers("head_joint_sha256" in plan)
            expected.update({k + "_sha256": v[1] for k, v in files.items()})
        elif adds_check:
            files = adds_helpers("adds_control_sha256" in plan)
            expected.update({k + "_sha256": v[1] for k, v in files.items()})
        elif gate_parity:
            expected.update(
                gate_trial_sha256=GATE_TRIAL, gate_kernel_sha256=GATE_KERNEL
            )
        elif gate:
            expected.update(gate_observer_sha256=GATE_OBSERVER)
        elif overlap:
            expected.update(aux_overlap_sha256=AUX_OVERLAP_SHA256)
        elif joint:
            expected.update(
                tpf_joint_sha256=TPF_JOINT_BUNDLE, tpf_joint_text=dict(TPF_JOINT_TEXT)
            )
        elif slots:
            expected.update(slot_observer_sha256=SLOT_OBSERVER)
            if "slot_inputs_sha256" in plan:
                expected.update(slot_inputs_sha256=SLOT_INPUTS)
        elif residual:
            expected.update(
                residual_trial_sha256=RESIDUAL_TRIAL,
                residual_bf16_sha256=RESIDUAL_BF16,
            )
        else:
            expected.update(bmm_observer_sha256=BMM_OBSERVER)
        if bmm and "bmm_trial_sha256" in plan:
            expected.update(bmm_trial_sha256=BMM_TRIAL, bmm_pack_sha256=BMM_PACK)
    elif scale:
        del expected["phase_probe_reference"]
        expected.update(
            stack16=True,
            nodes=2,
            parent_job=8433,
            audit_job=8432,
            patch_sha256=STACK_PLACEMENT_PATCH,
        )
        if plan.get("case") == "candidate-smoke":
            del expected["observe"]
            expected.update(
                case="candidate-smoke",
                jobs=[["candidate", "candidate-smoke", "markers"]],
                first=203,
                last=203,
                stop=205,
            )
        else:
            prior = plan.get("stack16_smoke_reference")
            if type(prior) is not str or not re.fullmatch(
                "profiling/repeat-[a-zA-Z0-9]{8}/candidate/runs/compare-turbo-768-[1-9][0-9]*",
                prior,
            ):
                raise ValueError("Expected a private 2×8 smoke reference")
            expected.update(
                case="candidate-scale",
                jobs=[["candidate", "candidate-scale", "off"]],
                stop=400,
                stack16_smoke_reference=prior,
            )
    elif packing or fusion or gating:
        if gating:
            case, keys, files = "gate-pair", GATE_KEYS, gate_files()
        elif fusion:
            case, keys, files = "residual-pair", RESIDUAL_KEYS, residual_files()
        else:
            case, keys, files = "bmm-pair", BMM_KEYS, bmm_files()
        expected.update(
            case=case,
            jobs=[["candidate", key, "off"] for key in keys],
            stop=400,
            patch_sha256=STACK_PLACEMENT_PATCH,
            **{k: v for k, (_, v) in files.items()},
        )
    elif receiver_pair:
        expected.update(
            case="receiver-pair",
            jobs=[
                ["candidate", "candidate-sync", "off"],
                ["candidate", "candidate-receive", "off"],
            ],
            receiver_sha256=RECEIVER_SHA256,
            stop=400,
            patch_sha256=STACK_PLACEMENT_PATCH,
        )
        if loop:
            expected.update(receiver_loop=True, patch_sha256=STACK_LOOP_PATCH)
            expected["changes"].update(STACK_LOOP_CHANGES)
            expected["expected_calls"].append(CLIP_CALL)
    elif placement:
        expected.update(
            case="candidate-placement",
            jobs=[["candidate", "candidate-placement", "off"]],
            nodes=2,
            per_node=4,
            stop=400,
            patch_sha256=STACK_PLACEMENT_PATCH,
        )
    elif screen:
        del expected["phase_probe_reference"]
        expected.update(
            case="suite",
            backend="native",
            name="stack-loop",
            experiment="stack-loop",
            jobs=[
                ["candidate", "candidate-1", "off"],
                ["baseline", "turbo-1", "off"],
                ["baseline", "native-1", "off"],
            ],
            arms=["native", "turbo", "candidate"],
            pairs=1,
            seeds=list(range(5)),
            curve_exports=True,
            observation_hashes=True,
            matched_screen=True,
            patch_sha256=LOOP_SCREEN_PATCH,
            chunk_dispatch_sha256=LOOP_STACK_HOOKS,
            changes=STACK_LOOP_CHANGES,
            expected_calls=[PREP_CALL, CHUNK_CALL, CLIP_CALL],
        )
        core = LOOP_SCREEN_CORE
    elif loop:
        del expected["observe"], expected["phase_probe_reference"]
        expected.update(
            case="candidate-smoke",
            jobs=[["candidate", "candidate-smoke", "markers"]],
            first=203,
            last=203,
            stop=205,
            stack_loop=True,
            patch_sha256=STACK_LOOP_PATCH,
        )
        expected["changes"].update(STACK_LOOP_CHANGES)
        expected["expected_calls"].append(CLIP_CALL)
    elif plan.get("nodes") == 2:
        expected.update(nodes=2, per_node=4)
    if not receiver_pair and "receiver_sha256" in plan:
        if (
            bmm
            or residual
            or gate
            or joint
            or overlap
            or slots
            or index
            or packing
            or fusion
            or gating
            or loop
            or placement
            or screen
            or plan.get("nodes") != 1
            or plan["receiver_sha256"] not in (PREFIX_RECEIVER_SHA256, RECEIVER_SHA256)
        ):
            raise ValueError("Expected the one-host phase probe for background receive")
        expected.update(receiver_sha256=plan["receiver_sha256"])
    if "aux_queue_sha256" in plan:
        if (
            expected["case"] != "candidate-phases"
            or plan.get("nodes") != 1
            or plan.get("receiver_sha256") != RECEIVER_SHA256
            or "kernel_window_sha256" in plan
            or "slot_window_sha256" in plan
        ):
            raise ValueError("Auxiliary queue clocks require the 1×8 receiver probe")
        expected.update(aux_queue_sha256=AUX_QUEUE_SHA256)
    if "kernel_window_sha256" in plan:
        if (
            bmm
            or residual
            or gate
            or joint
            or overlap
            or slots
            or index
            or packing
            or fusion
            or gating
            or loop
            or screen
            or placement
            or receiver_pair
            or "receiver_sha256" in plan
            or plan.get("nodes") != 1
        ):
            raise ValueError("Kernel recording requires the original 1×8 phase probe")
        expected.update(kernel_window_sha256=KERNEL_WINDOW_SHA256)
    if "slot_window_sha256" in plan:
        if (
            expected["case"] != "candidate-phases"
            or plan.get("nodes") != 1
            or "receiver_sha256" in plan
            or "kernel_window_sha256" in plan
        ):
            raise ValueError("Memory observation requires the original 1×8 phase probe")
        expected.update(
            slot_window_sha256=SLOT_OBSERVER,
            slot_collectives_sha256=SLOT_COLLECTIVES,
        )
    manifests = plan.get("manifests")
    if (
        plan.keys()
        != expected.keys() | {"manifests", "launcher_sha256", "patch_sha256"}
        or any(
            type(plan[k]) is not type(v) or plan[k] != v for k, v in expected.items()
        )
        or not isinstance(manifests, dict)
        or manifests.get("candidate/core") != core
        or (screen and manifests.get("baseline/core") != LOOP_SCREEN_CONTROL)
        or (screen and any(type(value) is not int for value in plan["seeds"]))
        or (
            (
                loop
                or placement
                or receiver_pair
                or scale
                or bmm
                or packing
                or fusion
                or gating
                or gate
                or joint
                or overlap
                or slots
                or residual
                or index
            )
            and manifests.get("baseline/core") != STACK_CONTROL_CORE
        )
        or manifests.get("baseline/helpers") != manifests.get("candidate/helpers")
        or set(manifests)
        != {f"{s}/{m}" for s in ("baseline", "candidate") for m in ("core", "helpers")}
        or not all(
            isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
            for v in (
                *manifests.values(),
                plan["launcher_sha256"],
                plan["patch_sha256"],
            )
        )
    ):
        if index:
            raise ValueError("Unexpected compiled stack indexing smoke")
        if gate:
            raise ValueError("Unexpected BF16 gate diagnostic")
        if joint:
            raise ValueError("Unexpected joint attention diagnostic")
        if overlap:
            raise ValueError("Unexpected auxiliary overlap diagnostic")
        if slots:
            raise ValueError("Unexpected attention slot diagnostic")
        if gating:
            raise ValueError("Unexpected gate comparison")
        if fusion:
            raise ValueError("Unexpected residual comparison")
        if packing:
            raise ValueError("Unexpected BMM comparison")
        if bmm:
            raise ValueError("Unexpected BMM layout probe")
        if scale:
            raise ValueError("Unexpected 16-rank compiled continuation")
        if receiver_pair:
            raise ValueError("Unexpected compiled stack receiver comparison")
        if placement:
            raise ValueError("Unexpected 2×4 compiled stack placement")
        if screen:
            raise ValueError("Unexpected compiled stack optimizer comparison")
        if loop:
            raise ValueError("Unexpected compiled stack optimizer smoke")
        raise ValueError("Unexpected 1×8 or 2×4 compiled stack phase probe")


def graph_probe_check(plan):
    """Check the archived clean reference before requesting hardware."""
    evidence = ""
    if plan["case"] in (
        "receiver-pair",
        "bmm-pair",
        "residual-pair",
        "gate-pair",
        "stack-index-pair",
        "stack-optimizer-pair",
        "stack-adds-pair",
        "stack-head-pair",
        "stack-joint-pair",
    ):
        import inspect

        if __package__:
            from scripts.openbind.profiling import compile_chunk
        else:
            import compile_chunk

        if plan["case"] == "stack-index-pair":
            if __package__:
                from scripts.openbind.profiling import stack_index_pair
            else:
                import stack_index_pair

            stack_index_pair.validate_plan(plan)
        elif plan["case"] == "stack-adds-pair":
            # The local launcher has the base reader. In the isolated snapshot
            # both the reader and ADDS_HELPERS already describe the new modes.
            if "stack_softmax_pair" in plan and "softmax_kernel" not in ADDS_HELPERS:
                if __package__:
                    from scripts.openbind.profiling import (
                        stack_softmax_prepare as stack_adds_pair,
                    )
                else:
                    import stack_softmax_prepare as stack_adds_pair
            elif __package__:
                from scripts.openbind.profiling import stack_adds_pair
            else:
                import stack_adds_pair

            stack_adds_pair.validate_plan(plan)
        elif plan["case"] == "stack-head-pair":
            if __package__:
                from scripts.openbind.profiling import stack_head_pair
            else:
                import stack_head_pair

            stack_head_pair.validate_plan(plan)
        elif plan["case"] == "stack-joint-pair":
            if __package__:
                from scripts.openbind.profiling import stack_joint_pair
            else:
                import stack_joint_pair

            stack_joint_pair.validate_plan(plan)
        elif plan["case"] == "stack-optimizer-pair":
            if __package__:
                from scripts.openbind.profiling import stack_optimizer_pair
            else:
                import stack_optimizer_pair

            stack_optimizer_pair.validate_plan(plan)
        elif plan["case"] == "bmm-pair":
            validate_bmm_pair(plan)
        elif plan["case"] == "gate-pair":
            validate_gate_pair(plan)
        elif plan["case"] == "residual-pair":
            validate_residual_pair(plan)
        else:
            validate_receiver_pair(plan)
        required = {
            "turbo_attention": 360,
            "turbo_trimul": 360,
            "turbo_trimul_fallback": 16,
            "_cueq_triangle_attn": 16,
            NORM_CALL: 492,
            GRAD_CALL: 468,
            PREP_CALL: 1,
            CHUNK_CALL: 32,
        }
        # The stage check runs before uploading a snapshot. Supply the same
        # stdlib validator that will check both runs and their archived inputs.
        evidence = f"""
calls = json.loads((run / "dispatch.json").read_text())
if (not all(type(v) is int and v >= 0 for v in calls.values())
    or any(calls.get(k) != v for k, v in {required!r}.items())
    or any(calls.get(k, 0) for k in ({CLIP_CALL!r}, "turbo_attention_fallback", "_cueq_triangle_mult"))):
    raise ValueError("Unexpected dispatch for job 9310")
{inspect.getsource(compile_chunk.validate)}
paths = [run / f"chunk-{{r:05d}}.json" for r in range(8)]
if sorted(run.glob("chunk-*.json")) != paths or any(p.is_symlink() for p in paths):
    raise ValueError("Incomplete compiler evidence for job 9310")
for rank, path in enumerate(paths):
    validate(json.loads(path.read_bytes()), rank, smoke=False)
"""
    job = (
        9310
        if plan["case"]
        in (
            "candidate-phases",
            "candidate-placement",
            "receiver-pair",
            "bmm-pair",
            "stack-index-pair",
            "stack-optimizer-pair",
            "stack-adds-pair",
            "stack-head-pair",
            "stack-joint-pair",
            "residual-pair",
            "gate-pair",
        )
        else 9174
    )
    # Both receiver variants compare against the original 9310 core.
    reference_core = PHASE_CORE if job == 9310 else plan["manifests"]["candidate/core"]
    return f"""python3 - "$STAGE/$OF3_PROBE_REFERENCE" "$STAGE/runs/$PARENT" <<'OF3_PROBE'
import hashlib, json, sys
from pathlib import Path
run, parent = map(Path, sys.argv[1:])
receipt = json.loads((run / "verified.json").read_text())
if receipt["global_step"] != 400 or receipt["next_epoch"] != 2:
    raise ValueError("Missing completed clean run {job}")
if hashlib.sha256((run.parents[1] / "preflight/core").read_bytes()).hexdigest() != "{reference_core}":
    raise ValueError("Mismatched probe reference source")
runtime = "runtime-8399.sha256"
if (run / runtime).read_bytes() != (parent.parents[1] / "env" / runtime).read_bytes():
    raise ValueError("Wrong runtime for job {job}")
digest = json.loads((parent / "verified.json").read_text())["sha256"]
sources = [line.split("  ", 1)[0] for line in (run / "inputs.sha256").read_text().splitlines() if line.endswith(".ckpt")]
if sources != [digest]:
    raise ValueError("Wrong source checkpoint for job {job}")
{evidence}OF3_PROBE"""


def shared_loaders(plan, baseline, candidate):
    if plan["loader_sha256"] != baseline:
        return False
    if plan.get("shared_readinto"):
        depth = plan.get("shared_prefetch")
        if (
            not reader_depth(plan.get("experiment"), depth)
            or baseline != READER_LOADERS[depth]
        ):
            return False
    if plan.get("experiment") in ("pack-perms", "pack-readinto"):
        return plan["shared_prefetch"] == 8 and (baseline, candidate) == PACKED_LOADERS
    return baseline == candidate


def snapshot(dest, ref):
    # Compare complete trees so tracked deletions are preserved.
    if ref:
        with tempfile.TemporaryFile() as stream:
            subprocess.run(
                ["git", "archive", ref, "openfold3", "pyproject.toml"],
                cwd=ROOT,
                stdout=stream,
                check=True,
            )
            stream.seek(0)
            with tarfile.open(fileobj=stream) as archive:
                if any(not (m.isfile() or m.isdir()) for m in archive):
                    raise ValueError("Reference contains a link or special file")
                archive.extractall(dest, filter="data")
    else:
        tracked = git("ls-files", "-z", "--", "openfold3", "pyproject.toml").split(
            b"\0"
        )
        others = git(
            "ls-files", "--others", "--exclude-standard", "-z", "--", "openfold3"
        ).split(b"\0")
        for entry in set(tracked + others) - {b""}:
            name = os.fsdecode(entry)
            src = ROOT / name
            if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
                raise ValueError(f"Unsupported link: {name}")
            if not src.exists():
                continue
            if entry in others and src.suffix not in {
                ".py",
                ".cpp",
                ".cu",
                ".cuh",
                ".h",
                ".hpp",
            }:
                raise ValueError(
                    f"Review and git add new asset or move it outside openfold3: {name}"
                )
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copy(src, target)
    if not (dest / "openfold3/__init__.py").is_file():
        raise ValueError("Incomplete source tree")
    return {
        str(p.relative_to(dest)): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()
    }


def manifest(path, records):
    if any(any(c in name for c in "\r\n\\") for name in records):
        raise ValueError("Unsupported manifest path")
    path.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(records.items()))
    )


def stack_placement_plan(plan):
    """Reduce the normal stack suite to a single clean candidate continuation."""
    if plan.get("case") != "suite" or plan.get("pairs") != 1:
        raise ValueError("Expected one compiled stack round")
    for key, value in (("nodes", 2), ("per_node", 4), ("train_seed", 42)):
        plan.setdefault(key, value)
    plan.update(
        case="candidate-placement",
        backend="turbo",
        observe=1,
        stop=400,
        phase_probe_reference=PHASE_PROBE_REFERENCE,
        jobs=[["candidate", "candidate-placement", "off"]],
    )
    for key in ("arms", "pairs", "seeds"):
        plan.pop(key, None)
    validate_stack_placement(plan)


def receiver_pair_plan(plan):
    """Use the same compiled tree for both a synchronous and a threaded run."""
    _compiled_pair_plan(plan, "receiver-pair", ("candidate-sync", "candidate-receive"))
    validate_receiver_pair(plan)


def bmm_pair_plan(plan):
    _compiled_pair_plan(plan, "bmm-pair", BMM_KEYS)
    validate_bmm_pair(plan)


def residual_pair_plan(plan):
    _compiled_pair_plan(plan, "residual-pair", RESIDUAL_KEYS)
    validate_residual_pair(plan)


def gate_pair_plan(plan):
    _compiled_pair_plan(plan, "gate-pair", GATE_KEYS)
    validate_gate_pair(plan)


def _compiled_pair_plan(plan, case, keys):
    if plan.get("case") != "suite" or plan.get("pairs") != 1:
        raise ValueError("Expected one compiled stack round")
    for key, value in (("nodes", 1), ("per_node", 8), ("train_seed", 42)):
        plan.setdefault(key, value)
    plan.update(
        case=case,
        backend="turbo",
        observe=1,
        stop=400,
        phase_probe_reference=PHASE_PROBE_REFERENCE,
        jobs=[["candidate", key, "off"] for key in keys],
    )
    for key in ("arms", "pairs", "seeds"):
        plan.pop(key, None)


def placement_plan(root, plan):
    """A single 16-rank continuation for a cross-placement comparison."""
    layout = (plan["nodes"], plan["per_node"])
    if layout not in ((2, 8), (4, 4)) or (
        plan["case"],
        plan["experiment"],
        plan["crop"],
        plan["candidate_backend"],
        plan["train_seed"],
        plan["turbo_runtime"],
    ) != ("suite", "prefetch-8", 384, "cueq", 42, 8399):
        raise ValueError("Expected the 16-rank depth-8 control")
    # The alternative launcher only changes the two helper files in the
    # temporary snapshot. Keep the audited model source manifests intact.
    patch = HERE / "placement-4x4.patch"
    modified = {"docs/research/baseline.py", "scripts/openbind/pilot.sbatch"}
    for side in ("baseline", "candidate"):
        src = root / side / "src"
        helpers = root / side / "preflight/helpers"
        if sha(helpers) != plan["manifests"][side + "/helpers"]:
            raise ValueError("Changed helper manifest")
        before = {
            str(p.relative_to(src)): sha(p) for p in src.rglob("*") if p.is_file()
        }
        subprocess.run(["git", "apply", str(patch)], cwd=src, check=True)
        after = {str(p.relative_to(src)): sha(p) for p in src.rglob("*") if p.is_file()}
        if (
            before.keys() != after.keys()
            or {k for k in before if before[k] != after[k]} != modified
        ):
            raise ValueError("Unexpected placement helper patch")
        names = [line.split("  ", 1)[1] for line in helpers.read_text().splitlines()]
        if not modified.issubset(names):
            raise ValueError("Missing placement helper")
        manifest(helpers, {name: after[name] for name in names})
        plan["manifests"][side + "/helpers"] = sha(helpers)
    if plan["manifests"]["baseline/helpers"] != plan["manifests"]["candidate/helpers"]:
        raise ValueError("Placement helper mismatch")
    plan.update(
        case="placement",
        backend="cueq",
        observe=1,
        stop=400,
        jobs=[["candidate", "placement", "off"]],
        placement_patch_sha256=sha(patch),
    )
    for key in ("arms", "pairs", "seeds"):
        del plan[key]


def experiment_snapshot(src, commit, experiment):
    """Check each patch separately, including overlapping file targets."""
    tree = snapshot(src, commit)
    if experiment == "stack-compile":
        # Shared layers are staged in prepare(), identically for both trees.
        experiment = "loss-compile"
    if experiment == "loss-compile":
        tree = apply_experiment(src, tree, "loss-reuse")
    if experiment in BF16_CALLS:
        tree = apply_experiment(src, tree, "pair-norm")
    if experiment == "pair-grad":
        tree = apply_experiment(src, tree, "pair-bf16")
    for change in GROUPS.get(experiment, (experiment,)):
        tree = apply_experiment(src, tree, change)
    return tree


def apply_experiment(src, before, experiment, *, overlay=None):
    target = EXPERIMENTS[experiment]
    patch = HERE / f"{overlay or experiment}.patch"
    subprocess.run(["git", "apply", str(patch)], cwd=src, check=True)
    after = {str(p.relative_to(src)): sha(p) for p in src.rglob("*") if p.is_file()}
    if before.keys() != after.keys() or {
        name for name in before if before[name] != after[name]
    } != {target}:
        raise ValueError(f"Expected exactly one modification to {target}")
    return after


def prepare(
    root,
    case,
    ref,
    pairs,
    crop=384,
    seeds=5,
    candidate="native",
    turbo_runtime=None,
    candidate_name=None,
    expected=(),
    expect_compile=False,
    screen=False,
    experiment=None,
    matched_screen=False,
    shared_prefetch=None,
    reference_prefetch=None,
    also_cueq=False,
    shared_readinto=False,
    shared_graph_loop=False,
    zip_stream=False,
    zip_wide_12=False,
    candidate_phases=False,
    stack_loop=False,
    threaded_receive=False,
    receiver_pair=False,
    zip_receiver_pair=False,
    phase_kernels=False,
    zip_index_pair=False,
    graph_norm_smoke=False,
    stack16=False,
    zip_norm_pair=False,
    zip16_pair=False,
    receiver_first=False,
    receiver_loop=False,
    bmm_probe=False,
    bmm_pack_check=False,
    bmm_pair=False,
    residual_check=False,
    adds_check=False,
    head_check=False,
    head_joint=False,
    adds_control=False,
    gate_parity=False,
    gate_check=False,
    tpf_joint_check=False,
    aux_overlap=False,
    slot_check=False,
    zip_suffix_pair=False,
    zip_gc_observe=False,
    gate_pair=False,
    residual_pair=False,
    zip_index_receiver=False,
    index_first=False,
    slot_window=False,
    aux_queue=False,
    stack_index_check=False,
    zip_suffix_receiver=False,
    zip_gc_schedule=False,
    suffix_first=False,
    zip_gc_clean=False,
    zip_suffix_gc=False,
    slot_inputs=False,
    sdpa_upstream=False,
    zip_reuse_pair=False,
):
    suite = case == "suite"
    if (
        type(sdpa_upstream) is not bool
        or sdpa_upstream
        and (experiment != "bias-sdpa" or matched_screen or screen or not suite)
    ):
        raise ValueError("Upstream gradient checks require an isolated SDPA smoke")
    if type(adds_control) is not bool or (adds_control and adds_check is not True):
        raise ValueError("An isolated derivative check is required")
    if type(slot_inputs) is not bool or (slot_inputs and not slot_check):
        raise ValueError("Packed input verification requires the slot observer")
    if (
        type(stack_index_check) is not bool
        or type(adds_check) is not bool
        or type(head_check) is not bool
        or type(head_joint) is not bool
        or (head_joint and not head_check)
        or type(gate_parity) is not bool
        or type(gate_check) is not bool
        or type(tpf_joint_check) is not bool
        or type(aux_overlap) is not bool
        or type(slot_check) is not bool
        or type(residual_check) is not bool
        or (
            (
                residual_check
                or gate_check
                or adds_check
                or head_check
                or gate_parity
                or tpf_joint_check
                or aux_overlap
                or slot_check
                or stack_index_check
            )
            and any(
                (
                    bmm_probe,
                    bmm_pack_check,
                    bmm_pair,
                    gate_pair,
                    residual_pair,
                    sum(
                        (
                            stack_index_check,
                            tpf_joint_check,
                            aux_overlap,
                            slot_check,
                            residual_check,
                            gate_check,
                            adds_check,
                            head_check,
                            gate_parity,
                        )
                    )
                    > 1,
                )
            )
        )
    ):
        raise ValueError("Choose a single compiled diagnostic")
    if type(gate_pair) is not bool or (gate_pair and (bmm_pair or residual_pair)):
        raise ValueError("Expected a standalone gate comparison")
    if type(residual_pair) is not bool or (residual_pair and bmm_pair):
        raise ValueError("Expected a standalone residual comparison")
    if type(bmm_pair) is not bool or (
        (bmm_pair or residual_pair or gate_pair)
        and any(
            (
                not suite,
                receiver_pair,
                stack16,
                bmm_pack_check,
                bmm_probe,
                receiver_loop,
            )
        )
    ):
        if gate_pair:
            raise ValueError("Expected a standalone gate comparison")
        if residual_pair:
            raise ValueError("Expected a standalone residual comparison")
        raise ValueError("Expected a standalone BMM comparison")
    if type(bmm_pack_check) is not bool or (bmm_pack_check and bmm_probe is not False):
        raise ValueError("Choose either the layout probe or the packing check")
    bmm_probe = bmm_probe or bmm_pack_check
    if type(bmm_probe) is not bool or (
        (
            bmm_probe
            or residual_check
            or gate_check
            or adds_check
            or head_check
            or gate_parity
            or tpf_joint_check
            or aux_overlap
            or slot_check
            or stack_index_check
        )
        and (
            not suite
            or experiment != "stack-compile"
            or pairs != 1
            or any(
                (
                    candidate_phases,
                    receiver_pair,
                    stack_loop,
                    stack16,
                    screen,
                    matched_screen,
                    expected,
                )
            )
        )
    ):
        raise ValueError("Expected one isolated compiled diagnostic")
    if stack16 and (
        not suite
        or experiment != "stack-compile"
        or pairs != 1
        or any(
            (
                stack_loop,
                matched_screen,
                screen,
                expected,
                candidate_phases,
                receiver_pair,
            )
        )
    ):
        raise ValueError("Expected only the 16-rank stack-compile probe")
    if graph_norm_smoke:
        if not (
            suite
            and experiment == "graph-loop"
            and ref == BASE
            and pairs == 1
            and candidate == "cueq"
            and shared_prefetch == 12
            and shared_readinto
            and turbo_runtime == 8399
            and crop == 384
            and not any(
                (stack_loop, screen, matched_screen, shared_graph_loop, expect_compile)
            )
        ):
            raise ValueError("Expected the 384 cuEq graph-loop probe at depth 12")
        expected = (*expected, NORM_CALL, GRAD_CALL)
    if phase_kernels and (not candidate_phases or threaded_receive):
        raise ValueError("Use the original phase probe for CUDA kernel recording")
    if type(slot_window) is not bool or (
        slot_window and (not candidate_phases or threaded_receive or phase_kernels)
    ):
        raise ValueError("Use the original phase probe for slot memory")
    if threaded_receive and not candidate_phases:
        raise ValueError("Background receive requires the compiled phase probe")
    if type(aux_queue) is not bool or (aux_queue and not threaded_receive):
        raise ValueError("Auxiliary queue clocks require background receive")
    if type(receiver_loop) is not bool or (
        receiver_loop and not (suite and receiver_pair)
    ):
        raise ValueError("The batched optimizer requires a compiled receiver pair")
    if (receiver_pair or bmm_pair or residual_pair or gate_pair) and (
        experiment != "stack-compile"
        or pairs != 1
        or any((candidate_phases, stack_loop, matched_screen, screen, expected))
        or candidate_name not in (None, "stack-compile")
    ):
        raise ValueError("Expected one clean compiled stack receiver pair")
    stack = experiment in STACK_TRIALS
    loop_screen = experiment == "stack-loop"
    if loop_screen:
        if (
            stack_loop
            or not matched_screen
            or pairs != 1
            or seeds != 5
            or screen
            or tuple(expected) not in ((), (PREP_CALL, CHUNK_CALL, CLIP_CALL))
            or candidate_name not in (None, "stack-loop")
            or candidate_phases
            or shared_graph_loop
        ):
            raise ValueError("Expected a clean optimizer screen with five seeds")
        candidate_name = "stack-loop"
        # Dashboard replay supplies the complete pinned list. The chunk branch
        # below derives it again for both the explicit and abbreviated CLI.
        expected = ()
    if stack_loop and (
        not stack
        or candidate_phases
        or pairs != 1
        or matched_screen
        or screen
        or expected
        or candidate_name not in (None, "stack-compile")
    ):
        raise ValueError("Expected an isolated compiled stack optimizer smoke")
    if candidate_phases and (not stack or pairs != 1 or matched_screen or screen):
        raise ValueError("Expected an isolated compiled stack prefix")
    if type(zip_reuse_pair) is not bool or (
        zip_reuse_pair
        and not (zip_suffix_pair and zip_suffix_receiver and zip_suffix_gc)
    ):
        raise ValueError("Eager reuse requires the scheduled depth-12 pair")
    if type(zip_suffix_pair) is not bool or (
        zip_suffix_pair
        and (
            not zip_wide_12
            or pairs != 1
            or any((zip_receiver_pair, zip_index_pair, zip_norm_pair, zip16_pair))
        )
    ):
        raise ValueError("Expected one isolated depth-12 ZIP activation comparison")
    if zip_stream and zip_wide_12:
        raise ValueError("Choose one ZIP comparison")
    if type(receiver_first) is not bool or (receiver_first and not zip_receiver_pair):
        raise ValueError("Receiver-first scheduling requires the depth-12 ZIP pair")
    if type(zip_gc_clean) is not bool or (
        zip_gc_clean and (not zip_receiver_pair or zip_gc_observe or zip_gc_schedule)
    ):
        raise ValueError("Clean collection timing requires an isolated receiver pair")
    if type(zip_gc_schedule) is not bool or (
        zip_gc_schedule and (not zip_receiver_pair or receiver_first or zip_gc_observe)
    ):
        raise ValueError(
            "Collection scheduling requires a separate receiver comparison"
        )
    if type(zip_gc_observe) is not bool or (
        zip_gc_observe and (not zip_receiver_pair or receiver_first)
    ):
        raise ValueError("The GC diagnostic requires a synchronous-first receiver pair")
    if zip_receiver_pair and (not zip_wide_12 or pairs != 1):
        raise ValueError("Expected one receiver pair with the depth-12 wide decoder")
    if zip_index_pair and (not zip_wide_12 or pairs != 1 or zip_receiver_pair):
        raise ValueError("Expected one isolated depth-12 ZIP index pair")
    if type(zip_index_receiver) is not bool or (
        zip_index_receiver and zip_index_pair is not True
    ):
        raise ValueError("Background indexing requires the depth-12 index pair")
    if type(index_first) is not bool or (index_first and not zip_index_receiver):
        raise ValueError("Index-first scheduling requires both background receivers")
    if type(zip_suffix_receiver) is not bool or (
        zip_suffix_receiver and not zip_suffix_pair
    ):
        raise ValueError("Background retention requires a depth-12 suffix pair")
    if type(suffix_first) is not bool or (suffix_first and not zip_suffix_receiver):
        raise ValueError("Suffix-first scheduling requires both background receivers")
    if type(zip_suffix_gc) is not bool or (zip_suffix_gc and not zip_suffix_receiver):
        raise ValueError("Collection scheduling requires retention with delivery")
    zip_background = zip_receiver_pair or zip_index_receiver or zip_suffix_receiver
    if zip_norm_pair and (
        not zip_wide_12 or pairs != 1 or zip_receiver_pair or zip_index_pair
    ):
        raise ValueError("Expected one isolated depth-12 ZIP normalization pair")
    if zip16_pair and (
        not zip_wide_12
        or pairs != 1
        or zip_receiver_pair
        or zip_index_pair
        or zip_norm_pair
    ):
        raise ValueError("Expected one isolated two-host ZIP decoder comparison")
    zip_comparison = zip_stream or zip_wide_12
    if zip_comparison:
        single = any(
            (
                zip_receiver_pair,
                zip_index_pair,
                zip_norm_pair,
                zip16_pair,
                zip_suffix_pair,
            )
        )
        if __package__:
            from scripts.openbind.profiling import zip_compare
        else:
            import zip_compare

        if (
            case != "S01"
            or ref != BASE
            or pairs != (1 if single else 3)
            or crop != 384
            or turbo_runtime != 8399
            or any(
                (
                    expected,
                    shared_prefetch,
                    reference_prefetch,
                    experiment,
                    shared_readinto,
                    shared_graph_loop,
                    expect_compile,
                    screen,
                    matched_screen,
                    also_cueq,
                )
            )
        ):
            raise ValueError("Unexpected S01 ZIP comparison settings")
        zip_experiment = "zip-wide-12" if zip_wide_12 else "zip-stream"
        if zip16_pair:
            if __package__:
                from scripts.openbind.profiling import zip16_stage
            else:
                import zip16_stage

            zip_mode = zip16_stage.profile()
            zip16_stage.proof(ROOT)
        else:
            zip_mode = zip_compare.profile(zip_experiment)
            zip_compare.proof(ROOT, zip_experiment)
        shared_graph_loop = True
    elif shared_graph_loop and (
        case != "S01"
        or ref != BASE
        or pairs != 3
        or crop != 384
        or reference_prefetch != 8
        or experiment != "prefetch-12"
        or turbo_runtime != 8399
        or shared_readinto
        or expected
    ):
        raise ValueError("Expected three clean S01 graph-loop pairs at depths 8 and 12")
    if experiment in HYBRID_TRIALS:
        if (
            not suite
            or ref != BASE
            or shared_prefetch != 8
            or candidate != "turbo"
            or turbo_runtime != 8399
            or shared_readinto
            or crop not in NORM_REFERENCES
        ):
            raise ValueError("Expected a 640 or 768 hybrid control at depth 8")
        if experiment in BIAS_TRIALS:
            call = BIAS_ROUTES[experiment][0]
            if crop != 768 or expect_compile or tuple(expected) not in ((), (call,)):
                raise ValueError("Expected a single 768-token bias intervention")
            expected = (call,)
        elif not stack and NORM_CALL not in expected:
            expected = (*expected, NORM_CALL)
        if experiment in BF16_CALLS and BF16_CALLS[experiment] not in expected:
            expected = (*expected, BF16_CALLS[experiment])
    if experiment in CHUNK_TRIALS:
        if (
            not suite
            or ref != BASE
            or shared_prefetch != 8
            or candidate != ("turbo" if stack else "cueq")
            or (stack and also_cueq)
            or turbo_runtime != 8399
            or shared_readinto
            or crop != 768
            or expect_compile
            or tuple(expected) not in ((), (PREP_CALL, CHUNK_CALL))
        ):
            raise ValueError("Expected isolated compiled chunk at 768 and depth 8")
        expected = (PREP_CALL, CHUNK_CALL)
        if stack_loop or loop_screen or receiver_loop:
            expected = (*expected, CLIP_CALL)
        if stack_index_check:
            if (
                sha(HERE / "group-index.patch") != INDEX_PATCH
                or sha(HERE / "verify_group_index.py") != INDEX_VERIFIER
            ):
                raise ValueError("Changed ordered indexing patch or verifier")
            expected = (*expected, INDEX_CALL)
    if shared_readinto and (
        not suite
        or not reader_depth(experiment, shared_prefetch)
        or turbo_runtime != 8399
        or not experiment
        or any(
            EXPERIMENTS[k] == EXPERIMENTS["msa-readinto"]
            for k in GROUPS.get(experiment, (experiment,))
        )
    ):
        raise ValueError(
            "Shared reader requires an independent depth-8 experiment or depth-12 graph-loop"
        )
    if also_cueq and not (suite and matched_screen and candidate == "turbo"):
        raise ValueError("Additional cuEq control requires a matched TPF both screen")
    if reference_prefetch is not None and (
        case != "S01"
        or reference_prefetch not in PREFETCH_PAIRS
        or experiment != PREFETCH_PAIRS[reference_prefetch]
    ):
        raise ValueError("Use S01 to compare depth 4 vs 8 or depth 8 vs 12")
    if shared_prefetch is not None and (
        not suite
        or shared_prefetch not in (4, 8, 12)
        or not experiment
        or experiment.startswith("prefetch-")
    ):
        raise ValueError("Use a non-prefetch suite experiment for shared prefetch")
    if suite:
        backend, rank, lo, hi = "native", 0, 233, 237
    else:
        backend, crop, rank, lo, hi = CASES[case]
    commit = (
        git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
        .decode()
        .strip()
    )
    plan = dict(
        case=case,
        backend=backend,
        crop=crop,
        rank=rank,
        first=lo,
        last=hi,
        stop=331 if case == "S06" else 244,
        reference=commit,
        candidate_head=git("rev-parse", "HEAD").decode().strip(),
        jobs=[],
    )
    trees = []
    for side in ("baseline", "candidate"):
        base = root / side
        src = base / "src"
        (base / "preflight").mkdir(parents=True)
        (base / "runs").mkdir()
        src.mkdir()
        if zip_comparison:
            tree = experiment_snapshot(src, commit, f"prefetch-{zip_mode.depth}")
            plan.update(
                experiment=zip_experiment,
                zip_stream=True,
                observe=1,
                zip_parity_sha256=zip_mode.sha,
                candidate_head=commit,
            )
        elif side == "baseline" and reference_prefetch is not None:
            tree = experiment_snapshot(src, commit, f"prefetch-{reference_prefetch}")
            plan.update(reference_prefetch=reference_prefetch)
        elif side == "candidate" and experiment:
            tree = experiment_snapshot(src, commit, experiment)
            if graph_norm_smoke:
                for layer in ("pair-norm", "pair-bf16", "pair-grad"):
                    tree = apply_experiment(src, tree, layer)
            if stack_loop or receiver_loop:
                for layer in LOOP_PATCHES:
                    tree = apply_experiment(src, tree, layer)
            plan["experiment"] = experiment
            plan["candidate_head"] = commit
        else:
            tree = snapshot(src, commit if side == "baseline" else None)
        if shared_prefetch is not None:
            layer = f"prefetch-{shared_prefetch}"
            target = EXPERIMENTS[layer]
            tree = apply_experiment(src, tree, layer)
            if not trees:
                plan.update(shared_prefetch=shared_prefetch, loader_sha256=tree[target])
            elif not shared_loaders(plan, trees[0][target], tree[target]):
                raise ValueError("Unequal loader sources across matched arms")
        if shared_graph_loop:
            for layer in GROUPS["graph-loop"]:
                tree = apply_experiment(src, tree, layer)
        if (zip_index_pair or stack_index_check) and side == "candidate":
            tree = apply_experiment(src, tree, "group-index")
        if zip_suffix_pair and side == "candidate":
            change = "loss-reuse" if zip_reuse_pair else "ckpt-suffix"
            tree = apply_experiment(src, tree, change)
        if zip_norm_pair and side == "candidate":
            for layer in ("pair-norm", "pair-bf16", "pair-grad"):
                tree = apply_experiment(src, tree, layer)
        if shared_readinto or shared_graph_loop:
            tree = apply_experiment(src, tree, "msa-readinto")
            if tree[EXPERIMENTS["msa-readinto"]] != READER_SHA256:
                raise ValueError("Unexpected archive reader source")
            plan.update(shared_readinto=True, reader_sha256=READER_SHA256)
        if experiment in HYBRID_TRIALS:
            # The shared confidence pre-hook only acts on the two TPF arms.
            tree = apply_experiment(src, tree, "hybrid-attn")
            if tree[EXPERIMENTS["hybrid-attn"]] != HYBRID_SHA256:
                raise ValueError("Unexpected hybrid control")
            plan.update(hybrid_sha256=HYBRID_SHA256)
        if stack:
            for layer in ("pair-norm", "pair-bf16", "pair-grad"):
                tree = apply_experiment(src, tree, layer)
            tree = apply_experiment(src, tree, "pair-grad", overlay="stack-guard")
            if tree[EXPERIMENTS["pair-grad"]] != STACK_NORM:
                raise ValueError("Unexpected shared normalization source")
            plan.update(stack_norm_sha256=STACK_NORM)
        if loop_screen:
            for layer in ("loss-reuse", "loss-compile"):
                tree = apply_experiment(src, tree, layer)
            if tree[EXPERIMENTS["loss-compile"]] != CHUNK_SOURCE:
                raise ValueError("Unexpected compiled stack loss")
            tree = apply_experiment(
                src, tree, "loss-compile", overlay="stack-loop-guard"
            )
        trees.append(tree)
        manifest(base / "preflight/core", tree)
        helpers = [
            ROOT / "docs/research/baseline.py",
            *(HERE.parent / p for p in PILOT),
            *(HERE / p for p in TOOLS),
        ]
        if candidate_phases:
            helpers.append(HERE / "phase_clock.py")
        if aux_queue:
            observer = HERE / "aux_queue_clock.py"
            if sha(observer) != AUX_QUEUE_SHA256:
                raise ValueError("Changed auxiliary queue validator")
            helpers.extend((observer, HERE / "phase_energy.py"))
            plan["aux_queue_sha256"] = AUX_QUEUE_SHA256
        if slot_window:
            observer = HERE / "tpf_slot_observer.py"
            collective = HERE / "slot_collectives.py"
            if sha(observer) != SLOT_OBSERVER or sha(collective) != SLOT_COLLECTIVES:
                raise ValueError("Unexpected memory observer")
            plan.update(
                slot_window_sha256=SLOT_OBSERVER,
                slot_collectives_sha256=SLOT_COLLECTIVES,
            )
            helpers.extend((observer, collective))
        if head_check:
            helpers.extend(head_files(HERE, head_joint))
            files = head_helpers(head_joint)
            plan.update({k + "_sha256": v[1] for k, v in files.items()})
        if adds_check:
            helpers.extend(adds_files(HERE, adds_control))
            files = adds_helpers(adds_control)
            plan.update({k + "_sha256": v[1] for k, v in files.items()})
        if gate_parity:
            for filename, digest in (
                ("gate_trial.py", GATE_TRIAL),
                ("gate_bf16.py", GATE_KERNEL),
            ):
                helper = HERE / filename
                if sha(helper) != digest:
                    raise ValueError("Changed gate comparison helper")
                helpers.append(helper)
            plan.update(gate_trial_sha256=GATE_TRIAL, gate_kernel_sha256=GATE_KERNEL)
        if gate_check:
            observer = HERE / "gate_observer.py"
            if sha(observer) != GATE_OBSERVER:
                raise ValueError("Changed gate observer")
            plan.update(gate_observer_sha256=GATE_OBSERVER)
            helpers.append(observer)
        if aux_overlap:
            helpers.append(aux_overlap_file(HERE))
            plan.update(aux_overlap_sha256=AUX_OVERLAP_SHA256)
        if tpf_joint_check:
            helpers.extend(tpf_joint_files(HERE))
            plan.update(
                tpf_joint_sha256=TPF_JOINT_BUNDLE, tpf_joint_text=dict(TPF_JOINT_TEXT)
            )
        if slot_check:
            observer = HERE / "tpf_slot_observer.py"
            if sha(observer) != SLOT_OBSERVER:
                raise ValueError("Changed attention slot observer")
            plan.update(slot_observer_sha256=SLOT_OBSERVER)
            helpers.append(observer)
            if slot_inputs:
                inputs = HERE / "tpf_slot_inputs.py"
                if sha(inputs) != SLOT_INPUTS:
                    raise ValueError("Changed attention input checks")
                plan.update(slot_inputs_sha256=SLOT_INPUTS)
                helpers.append(inputs)
        if residual_check:
            trial = HERE / "residual_trial.py"
            kernel = HERE / "residual_bf16.py"
            if sha(trial) != RESIDUAL_TRIAL or sha(kernel) != RESIDUAL_BF16:
                raise ValueError("Changed residual trial or kernel")
            plan.update(
                residual_trial_sha256=RESIDUAL_TRIAL, residual_bf16_sha256=RESIDUAL_BF16
            )
            helpers.extend((trial, kernel))
        if bmm_probe:
            observer = HERE / "bmm_observer.py"
            if sha(observer) != BMM_OBSERVER:
                raise ValueError("Changed BMM observer")
            plan["bmm_observer_sha256"] = BMM_OBSERVER
            helpers.append(observer)
            if bmm_pack_check:
                pack = HERE / "check_bmm_pack.py"
                trial = HERE / "bmm_pack_trial.py"
                if sha(pack) != BMM_PACK or sha(trial) != BMM_TRIAL:
                    raise ValueError("Changed BMM packing or shadow check")
                plan.update(bmm_pack_sha256=BMM_PACK, bmm_trial_sha256=BMM_TRIAL)
                helpers.extend((pack, trial))
        if stack16:
            plan["stack16"] = True
            helpers.append(HERE / "stack16.py")
        if phase_kernels:
            window = HERE / "kernel_window.py"
            if sha(window) != KERNEL_WINDOW_SHA256:
                raise ValueError("Unexpected kernel recording helper")
            helpers.append(window)
            plan["kernel_window_sha256"] = KERNEL_WINDOW_SHA256
        if bmm_pair or residual_pair or gate_pair:
            if gate_pair:
                check_gate_files(HERE)
                files = gate_files()
                helpers.extend(
                    (HERE / "receiver_pair.py", HERE / "stack_index_pair.py")
                )
            elif residual_pair:
                check_residual_files(HERE)
                files = residual_files()
                helpers.append(HERE / "receiver_pair.py")
            else:
                check_bmm_files(HERE)
                files = bmm_files()
            for field, (filename, value) in files.items():
                helpers.append(HERE / filename)
                plan[field] = value
            helpers.append(HERE / "stack_placement.py")
        if threaded_receive or receiver_pair or zip_background:
            receiver = HERE / "queue_thread.py"
            if sha(receiver) != RECEIVER_SHA256:
                raise ValueError("Background receive helper changed")
            helpers.append(receiver)
            plan["receiver_sha256"] = RECEIVER_SHA256
        if receiver_pair or zip_background:
            wrapper = HERE / "receive_rank.py"
            if sha(wrapper) != RECEIVE_RANK_SHA256:
                raise ValueError("Receiver comparison entry point changed")
            helpers.append(wrapper)
            if not (zip_index_receiver or zip_suffix_receiver):
                helpers.append(HERE / "stack_placement.py")
        if zip_receiver_pair:
            entry = HERE / "zip_receive_rank.py"
            if sha(entry) != ZIP_RECEIVE_RANK_SHA256:
                raise ValueError("Unexpected 384 receiver entry point")
            helpers.extend((entry, HERE / "zip_receive.py", HERE / "receiver_pair.py"))
            if zip_gc_clean:
                clean = HERE / "zip_gc_clean_rank.py"
                if sha(clean) != GC_COUNTS:
                    raise ValueError("Changed clean collection entry point")
                helpers.append(clean)
                plan["gc_counts_sha256"] = GC_COUNTS
            if zip_gc_observe or zip_gc_schedule:
                gc_rank = HERE / "zip_gc_rank.py"
                if (
                    sha(gc_rank) != ZIP_GC_RANK_SHA256
                    or sha(HERE / "trainer_gc.py") != TRAINER_GC_SHA256
                ):
                    raise ValueError("Changed trainer collection observer")
                helpers.append(gc_rank)
                plan.update(
                    gc_rank_sha256=ZIP_GC_RANK_SHA256,
                    trainer_gc_sha256=TRAINER_GC_SHA256,
                )
                if zip_gc_schedule:
                    schedule = HERE / "zip_gc_schedule.py"
                    scheduled_rank = HERE / "zip_gc_scheduled_rank.py"
                    if (
                        sha(schedule) != GC_SCHEDULE
                        or sha(scheduled_rank) != GC_SCHEDULE_RANK
                    ):
                        raise ValueError("Changed collection scheduling sources")
                    helpers.extend((schedule, scheduled_rank))
                    plan.update(
                        gc_schedule_sha256=GC_SCHEDULE,
                        gc_schedule_rank_sha256=GC_SCHEDULE_RANK,
                    )
        if zip_index_pair:
            entry = HERE / "zip_index_rank.py"
            if sha(entry) != ZIP_INDEX_RANK_SHA256:
                raise ValueError("Unexpected 384 index entry point")
            helpers.extend(
                (
                    entry,
                    HERE / "zip_index.py",
                    HERE / "zip_receive.py",
                    HERE / "stack_placement.py",
                )
            )
            plan.update(index_pair_384=True, index_rank_sha256=ZIP_INDEX_RANK_SHA256)
            if zip_index_receiver:
                entry = HERE / "zip_index_receiver_rank.py"
                if sha(entry) != ZIP_INDEX_RECEIVER_RANK_SHA256:
                    raise ValueError("Changed index receiver entry point")
                helpers.extend((entry, HERE / "receiver_pair.py"))
                plan.update(
                    index_receiver_384=True,
                    index_receiver_rank_sha256=ZIP_INDEX_RECEIVER_RANK_SHA256,
                )
        if zip_suffix_pair:
            entry = HERE / "zip_suffix_rank.py"
            if sha(entry) != ZIP_SUFFIX_RANK_SHA256:
                raise ValueError("Unexpected 384 checkpoint entry point")
            helpers.extend(
                (
                    entry,
                    HERE / "zip_suffix.py",
                    HERE / "zip_index.py",
                    HERE / "zip_receive.py",
                    HERE / "stack_placement.py",
                )
            )
            plan.update(suffix_pair_384=True, suffix_rank_sha256=ZIP_SUFFIX_RANK_SHA256)
            if zip_suffix_receiver:
                entry = HERE / "zip_suffix_receiver_rank.py"
                if sha(entry) != ZIP_SUFFIX_RECEIVER_RANK_SHA256:
                    raise ValueError("Changed suffix receiver entry point")
                helpers.extend((entry, HERE / "receiver_pair.py"))
                plan.update(
                    suffix_receiver_384=True,
                    suffix_receiver_rank_sha256=ZIP_SUFFIX_RECEIVER_RANK_SHA256,
                )
                if zip_suffix_gc:
                    for name, expected in (
                        ("zip_suffix_gc_rank.py", ZIP_SUFFIX_GC_RANK_SHA256),
                        ("zip_gc_clean_rank.py", GC_COUNTS),
                        ("zip_receive_rank.py", ZIP_RECEIVE_RANK_SHA256),
                    ):
                        source = HERE / name
                        if source.is_symlink() or sha(source) != expected:
                            raise ValueError("Changed scheduled retention entry")
                        helpers.append(source)
                    plan.update(
                        suffix_gc_sha256=ZIP_SUFFIX_GC_RANK_SHA256,
                        suffix_counts_sha256=GC_COUNTS,
                    )
        if zip_norm_pair:
            entry = HERE / "zip_norm_rank.py"
            if sha(entry) != ZIP_NORM_RANK_SHA256:
                raise ValueError("Unexpected 384 normalization entry point")
            helpers.extend(
                (
                    entry,
                    HERE / "zip_norm.py",
                    HERE / "zip_receive.py",
                    HERE / "stack_placement.py",
                    HERE / "hopper_tails.py",
                )
            )
            plan.update(norm_pair_384=True, norm_rank_sha256=ZIP_NORM_RANK_SHA256)
        if zip_comparison:
            helpers.extend(
                ROOT / name for name in zip_mode.helpers if name != zip_compare.PILOT
            )
            helpers.extend((HERE / "zip_compare.py", ROOT / zip_mode.proof))
            if zip16_pair:
                plan.update(zip16_pair=True)
                helpers.extend(
                    HERE / name
                    for name in (
                        "zip16_stage.py",
                        "zip16_proof.py",
                        "hopper_checks.py",
                        "hopper_tails.py",
                        "stack_placement.py",
                    )
                )
        if experiment in CHUNK_TRIALS:
            chunk = HERE / "compile_chunk.py"
            source = CHUNK_SOURCE if side == "candidate" else CHUNK_BASE
            if loop_screen:
                source = LOOP_CHUNK_SOURCE
            if (
                sha(chunk) != CHUNK_SHA256
                or tree[EXPERIMENTS["loss-compile"]] != source
            ):
                raise ValueError("Unexpected dynamic chunk implementation")
            helpers.append(chunk)
            plan.update(
                chunk_sha256=CHUNK_SHA256,
                chunk_dispatch_sha256=LOOP_STACK_HOOKS
                if loop_screen
                else STACK_HOOKS
                if stack
                else CHUNK_HOOKS,
            )
        if experiment in BIAS_TRIALS:
            _, digest, observer_sha = BIAS_ROUTES[experiment]
            key = experiment.replace("-", "_")
            observer = HERE / f"verify_{key}.py"
            source = digest if side == "candidate" else BIAS_BASE
            if tree[EXPERIMENTS[experiment]] != source or sha(observer) != observer_sha:
                raise ValueError("Unexpected bias sources")
            helpers.append(observer)
            plan[f"{key}_sha256"] = digest
            plan["bias_observer_sha256"] = observer_sha
            if sdpa_upstream:
                upstream = HERE / "verify_sdpa_upstream.py"
                if sha(upstream) != SDPA_UPSTREAM:
                    raise ValueError("Changed SDPA upstream observer")
                helpers.append(upstream)
                plan.update(sdpa_upstream_sha256=SDPA_UPSTREAM)
        if graph_norm_smoke:
            probe = HERE / "norm384_probe.py"
            if sha(probe) != NORM384_PROBE_SHA:
                raise ValueError("Changed 384 normalization probe")
            helpers.append(probe)
            plan.update(norm384_probe_sha256=NORM384_PROBE_SHA)
        if stack or graph_norm_smoke or zip_norm_pair or experiment in NORM_EXPERIMENTS:
            plan.update(norm_sha256=NORM_SHA256)
            kernel = HERE / "pair_norm.py"
            if sha(kernel) != NORM_SHA256:
                raise ValueError("Normalization kernel differs from isolated replay")
            helpers.extend((kernel, HERE / "pair_layout.py"))
            if stack or graph_norm_smoke or zip_norm_pair or experiment in BF16_CALLS:
                direct = HERE / "pair_norm_bf16.py"
                if sha(direct) != DIRECT_SHA256:
                    raise ValueError("Direct BF16 kernel differs from isolated replay")
                helpers.append(direct)
                plan.update(direct_sha256=DIRECT_SHA256)
            if stack or graph_norm_smoke or zip_norm_pair or experiment == "pair-grad":
                grad = HERE / "pair_norm_grad.py"
                if sha(grad) != GRAD_SHA256:
                    raise ValueError("Backward kernel differs from isolated replay")
                helpers.append(grad)
                if not zip_norm_pair:
                    helpers.append(HERE / "verify_pair_grad.py")
                plan.update(grad_sha256=GRAD_SHA256)
        files = {}
        for file in helpers:
            name = str(file.relative_to(ROOT))
            target = src / name
            target.parent.mkdir(exist_ok=True, parents=True)
            copyfile(file, target)
            files[name] = sha(target)
        if experiment in CHUNK_TRIALS:
            # Stage the same observer code in both arms. It activates only on
            # candidate steps. Leave the audited pilot source untouched.
            subprocess.run(
                ["git", "apply", str(HERE / "compile-chunk-hooks.patch")],
                cwd=src,
                check=True,
            )
            hook = "scripts/openbind/dispatch.py"
            if sha(src / hook) != CHUNK_HOOKS:
                raise ValueError("Unexpected chunk hook")
            if stack:
                subprocess.run(
                    ["git", "apply", str(HERE / "stack-dispatch.patch")],
                    cwd=src,
                    check=True,
                )
            if loop_screen:
                if sha(src / hook) != STACK_HOOKS:
                    raise ValueError("Unexpected original stacked dispatch")
                subprocess.run(
                    ["git", "apply", str(HERE / "stack-loop-dispatch.patch")],
                    cwd=src,
                    check=True,
                )
            files[hook] = sha(src / hook)
            if files[hook] != plan["chunk_dispatch_sha256"]:
                raise ValueError("Unexpected stacked dispatch")
        if zip_comparison:
            subprocess.run(
                ["git", "apply", str(HERE / "zip-worker.patch")], cwd=src, check=True
            )
            if zip_wide_12:
                subprocess.run(
                    [
                        "git",
                        "apply",
                        "--directory=scripts/openbind/profiling",
                        str(HERE / "zip-wide.patch"),
                        str(HERE / "zip-worker-wide.patch"),
                    ],
                    cwd=src,
                    check=True,
                )
            if zip16_pair:
                subprocess.run(
                    [
                        "git",
                        "apply",
                        "--directory=scripts/openbind/profiling",
                        str(HERE / "zip-worker-16.patch"),
                    ],
                    cwd=src,
                    check=True,
                )
                zip16_stage.check_helpers(src)
            else:
                zip_compare.check_helpers(src, zip_experiment)
            files.update(zip_mode.helpers)
            if zip_background:
                subprocess.run(
                    [
                        "git",
                        "apply",
                        "--directory=scripts/openbind/profiling",
                        str(HERE / "receiver-384.patch"),
                    ],
                    cwd=src,
                    check=True,
                )
                target = "scripts/openbind/profiling/queue_thread.py"
                files[target] = sha(src / target)
                if files[target] != ZIP_RECEIVER_SHA256:
                    raise ValueError("Unexpected 384 receiver implementation")
                plan.update(receiver_sha256=ZIP_RECEIVER_SHA256)
                if zip_receiver_pair:
                    plan.update(receiver_pair_384=True)
        manifest(base / "preflight/helpers", files)
    a, b = trees
    plan["changes"] = {
        k: [a.get(k), b.get(k)]
        for k in sorted(a.keys() | b.keys())
        if a.get(k) != b.get(k)
    }
    if "pyproject.toml" in plan["changes"]:
        raise ValueError(
            "Dependency metadata changed. This comparison requires the same pinned environment."
        )
    if (suite or zip_index_pair or zip_norm_pair or zip_suffix_pair) and plan[
        "changes"
    ]:
        diff = subprocess.run(
            [
                "git",
                "diff",
                "--no-index",
                "--binary",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                "baseline/src/openfold3",
                "candidate/src/openfold3",
            ],
            cwd=root,
            stdout=subprocess.PIPE,
        )
        if diff.returncode != 1 or not diff.stdout:
            raise RuntimeError("Could not archive candidate delta")
        (root / "candidate.patch").write_bytes(diff.stdout)
        plan["patch_sha256"] = sha(root / "candidate.patch")
    plan["manifests"] = {
        f"{side}/{name}": sha(root / side / "preflight" / name)
        for side in ("baseline", "candidate")
        for name in ("core", "helpers")
    }
    plan["launcher_sha256"] = sha(HERE / "run_pair.sh")
    if suite:
        if candidate_name:
            plan["name"] = candidate_name
        if expected:
            plan["expected_calls"] = list(expected)
        if expect_compile:
            plan["compile_triangles"] = True
        plan.update(pairs=pairs, candidate_backend=candidate, seeds=list(range(seeds)))
        arms = ["native", "triton", "cueq", "candidate"]
        if turbo_runtime is not None:
            arms[3:3] = ["turboatt", "turbomul", "turbo"]
            plan.update(turbo_runtime=turbo_runtime, arms=arms)
        if matched_screen:
            if candidate == "native" or candidate not in arms:
                raise ValueError("Choose an optimized comparator in this runtime")
            arms = ["native", candidate, "candidate"]
            if also_cueq:
                arms.insert(1, "cueq")
                plan.update(also_cueq=True)
            plan.update(matched_screen=True, arms=arms)
        elif screen:
            arms = ["native", "candidate"]
            plan.update(screen=True, arms=arms)
        for i in range(pairs):
            # Alternate native/candidate order and reverse the order of the stock arms.
            order = arms if i % 2 == int(bool(candidate_name)) else arms[::-1]
            for arm in order:
                side = "candidate" if arm == "candidate" else "baseline"
                plan["jobs"].append([side, f"{arm}-{i + 1}", "off"])
    else:
        for i in range(pairs):
            for side in (
                ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
            ):
                plan["jobs"].append([side, f"clean-{i + 1}", "off"])
        if shared_graph_loop:
            plan.update(
                shared_graph_loop=True,
                turbo_runtime=turbo_runtime,
                expected_calls=[
                    CLIP_CALL,
                    "openfold3.core.model.structure.diffusion_module:_TokenReplay.run",
                ],
            )
            if zip_receiver_pair:
                plan["jobs"] = [
                    ["candidate", "clean-1", "off"],
                    ["candidate", "clean-2", "off"],
                ]
                if receiver_first:
                    plan["receiver_first"] = True
                    plan["jobs"].reverse()
            elif index_first:
                plan["index_first"] = True
                plan["jobs"].reverse()
            elif suffix_first:
                plan["suffix_first"] = True
                plan["jobs"].reverse()
        else:
            for side in ("baseline", "candidate"):
                plan["jobs"].append([side, case, "nsys"])
    if receiver_loop:
        plan["receiver_loop"] = True
    if (
        stack_loop
        or bmm_probe
        or residual_check
        or adds_check
        or head_check
        or gate_parity
        or gate_check
        or tpf_joint_check
        or aux_overlap
        or slot_check
        or stack_index_check
    ):
        # Even a direct prepare() caller must never get timing jobs here.
        plan.update(
            case="candidate-smoke",
            name="stack-compile",
            backend="turbo",
            nodes=1,
            per_node=8,
            train_seed=42,
            first=203,
            last=203,
            stop=205,
            jobs=[["candidate", "candidate-smoke", "markers"]],
        )
        for key in ("pairs", "arms", "seeds"):
            del plan[key]
        if stack_index_check:
            plan.update(
                stack_index_check=True,
                index_patch_sha256=INDEX_PATCH,
                index_verifier_sha256=INDEX_VERIFIER,
            )
            validate_stack_index(plan)
        elif bmm_probe:
            validate_bmm_probe(plan)
        elif head_check:
            validate_head(plan)
        elif adds_check:
            validate_adds(plan)
        elif gate_parity:
            validate_gate_trial(plan)
        elif gate_check:
            validate_gate_probe(plan)
        elif tpf_joint_check:
            validate_tpf_joint(plan)
        elif aux_overlap:
            validate_aux_overlap(plan)
        elif slot_check:
            validate_slot_probe(plan)
        elif residual_check:
            validate_residual_probe(plan)
        else:
            plan["stack_loop"] = True
            validate_stack_loop(plan)
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    copyfile(HERE / "run_pair.sh", root / "run_pair.sh")
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "case",
        nargs="?",
        default="suite",
        choices=["suite", *CASES],
        help="Default: native, Triton, cuEq and candidate. S01–S07 replay legacy trace pairs.",
    )
    p.add_argument("--crop", type=int, choices=(384, 640, 768))
    p.add_argument(
        "--experiment",
        choices=(*EXPERIMENTS, *GROUPS),
        help="Build the candidate from --base with one bundled patch, ignoring local model edits",
    )
    decoders = p.add_mutually_exclusive_group()
    decoders.add_argument(
        "--zip-stream",
        action="store_true",
        help="Compare native ZIP decoding with bounded reads at depth 8 on the shared S01 graph path",
    )
    decoders.add_argument(
        "--zip-wide-12",
        action="store_true",
        help="Compare wide native ZIP decoding with bounded reads at depth 12 on the shared S01 graph path",
    )
    p.add_argument(
        "--shared-graph-loop",
        action="store_true",
        help="Time three S01 depth 8 vs 12 pairs with graph-loop and bounded reads on both sides",
    )
    p.add_argument(
        "--turbo-runtime",
        type=int,
        help="Runtime job number for a 3.14 suite including all three TurboPairFormer arms",
    )
    p.add_argument(
        "--candidate-backend",
        choices=("native", "triton", "cueq", "turboatt", "turbomul", "turbo"),
    )
    p.add_argument(
        "--seeds",
        type=int,
        choices=(1, 5),
        help="Evaluation seeds per endpoint (default 5)",
    )
    p.add_argument(
        "--base", default=BASE, help="Reference Git revision (default: original study)"
    )
    p.add_argument(
        "--pairs",
        type=int,
        choices=range(4),
        default=1,
        help="Matched training rounds, or clean pairs before a trace pair",
    )
    p.add_argument("--host", default=os.getenv("OF3_HOST"))
    p.add_argument("--stage", default=os.getenv("OF3_STAGE"))
    p.add_argument("--node", default="auto")
    p.add_argument(
        "--reference-prefetch",
        type=int,
        choices=tuple(PREFETCH_PAIRS),
        help="Compare S01 depth 4 vs 8 or depth 8 vs 12 directly",
    )
    p.add_argument(
        "--shared-prefetch",
        type=int,
        choices=(4, 8, 12),
        help="Apply the same ordered prefetch depth to every arm of a suite experiment",
    )
    p.add_argument("--per-node", type=int, choices=(4, 8), default=8)
    p.add_argument(
        "--expandable",
        action="store_true",
        help="Use expandable CUDA memory segments in training",
    )
    p.add_argument("--train-seed", type=int, default=42)
    p.add_argument("--parent-job", type=int)
    p.add_argument("--audit-job", type=int)
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--check",
        action="store_true",
        help="Check remote inputs without staging or scheduling",
    )
    action.add_argument(
        "--submit", action="store_true", help="Stage, then queue jobs on Slurm"
    )
    p.add_argument(
        "--allow-identical",
        action="store_true",
        help="Allow deliberate repeatability checks",
    )
    p.add_argument(
        "--turbo-smoke",
        action="store_true",
        help="Check five distributed updates with both operators, no benchmark",
    )
    p.add_argument(
        "--name", help="Short candidate label. Named suites test the candidate first."
    )
    p.add_argument(
        "--expect-call",
        action="append",
        default=[],
        help="Required candidate first-batch call, e.g. openfold3.module:Class.forward",
    )
    p.add_argument(
        "--expect-compiled-triangles",
        action="store_true",
        help="Require Inductor evidence on all ranks for the two decorated native triangle forwards",
    )
    p.add_argument(
        "--also-cueq",
        action="store_true",
        help="Add cuEq as a fourth control arm on matched TPF both screens",
    )
    screens = p.add_mutually_exclusive_group()
    screens.add_argument(
        "--candidate-smoke",
        action="store_true",
        help="Run five audited candidate updates on one node or the 2×8 graph-loop control",
    )
    p.add_argument(
        "--stack-loop",
        action="store_true",
        help="Verify the three optimizer patches in the one-node stack-compile smoke only",
    )
    screens.add_argument(
        "--candidate-nsys",
        action="store_true",
        help="Capture rank-zero CUDA graph nodes in one 384-token graph-loop prefix",
    )
    screens.add_argument(
        "--candidate-phases",
        action="store_true",
        help="Observe 44 updates of the 768-token compiled stack on 1×8 or 2×4 GPUs",
    )
    p.add_argument(
        "--aux-queue",
        action="store_true",
        help="Measure the auxiliary queue in the one-host phase probe with delivery",
    )
    p.add_argument(
        "--slot-window",
        action="store_true",
        help="Check HBM at attention replay and gradient reductions through step 244",
    )
    p.add_argument(
        "--stack-16",
        dest="stack16",
        action="store_true",
        help="Use the 768-token audit 8432 and a sixteen-rank continuation of 8433",
    )
    p.add_argument(
        "--stack-16-delivery",
        action="store_true",
        help="Compare synchronous and background delivery on two full nodes after smoke 9367",
    )
    p.add_argument(
        "--stack-16-optimizer",
        action="store_true",
        help="Replay or compare batched optimizer work at 768 on two full nodes",
    )
    p.add_argument(
        "--optimizer-after",
        metavar="VERIFIED_OPTIMIZER_SMOKE_RUN",
        help="Verified batched optimizer replay for the 16-rank timing pair",
    )
    screens.add_argument(
        "--scale-after",
        metavar="VERIFIED_SMOKE_RUN",
        help="One 2×8 continuation after a verified --stack-16 smoke, stage-relative run",
    )
    p.add_argument(
        "--phase-kernels",
        action="store_true",
        help="Add rank-zero CUDA and NVTX capture on steps 232–238 of the 1×8 phase probe",
    )
    p.add_argument(
        "--graph-norm-smoke",
        action="store_true",
        help="Check ordered backward on the 384 cuEq graph-loop smoke at depth 12",
    )
    p.add_argument(
        "--graph-reuse-smoke",
        action="store_true",
        help="Check detached eager reuse with actual upstream gradients on the 384 graph loop",
    )
    screens.add_argument(
        "--stack-placement",
        action="store_true",
        help="Time one 200-update continuation of the 768-token compiled stack on 2×4 GPUs",
    )
    screens.add_argument(
        "--receiver-pair",
        action="store_true",
        help="Time synchronous then background receipt on the same 1×8 compiled 768 stack",
    )
    screens.add_argument(
        "--gate-pair",
        action="store_true",
        help="Time unfused then fused BF16 gates on the same 1×8 compiled 768 stack",
    )
    screens.add_argument(
        "--residual-pair",
        action="store_true",
        help="Time plain then fused BF16 residuals on the same 1×8 compiled 768 stack",
    )
    screens.add_argument(
        "--stack-adds-pair",
        action="store_true",
        help="Compare stock and ordered attention additions with background delivery",
    )
    screens.add_argument(
        "--stack-head-pair",
        action="store_true",
        help="Compare stock and direct Q/K/V stores with background delivery",
    )
    screens.add_argument(
        "--stack-joint-pair",
        action="store_true",
        help="Compare stock and specialized H100 attention with background delivery",
    )
    screens.add_argument(
        "--stack-optimizer-pair",
        action="store_true",
        help="Time standard and batched optimizer work with delivery on 1×8 at 768",
    )
    screens.add_argument(
        "--stack-index-pair",
        action="store_true",
        help="Time ordinary and ordered indexing with background delivery on 1×8 at 768",
    )
    screens.add_argument(
        "--bmm-pair",
        action="store_true",
        help="Time stock then packed BMM on the same 1×8 compiled 768 stack",
    )
    p.add_argument(
        "--stack-softmax",
        action="store_true",
        help="Compare ordered additions with and without strided softmax fusion in --stack-adds-pair",
    )
    p.add_argument(
        "--receiver-loop",
        action="store_true",
        help="Use the batched optimizer in both arms of --receiver-pair or --stack-adds-pair",
    )
    p.add_argument(
        "--adds-control",
        action="store_true",
        help="measure live versus detached stock and fused VJPs with --adds-check",
    )
    p.add_argument(
        "--softmax-check",
        action="store_true",
        help="replay the synthetic warp softmax with the observed backward autocast",
    )
    bmm = p.add_mutually_exclusive_group()
    bmm.add_argument(
        "--stack-index-check",
        action="store_true",
        help="Verify ordered indexing in a five-update 768-token compiled smoke",
    )
    bmm.add_argument(
        "--head-check",
        action="store_true",
        help="Verify head-major projection outputs and gradients on stock inputs",
    )
    p.add_argument(
        "--head-joint",
        action="store_true",
        help="Substitute Q/K/V stores and verify full attention gradients with --head-check",
    )
    p.add_argument(
        "--output-leaf-check",
        action="store_true",
        help="Check the output gate only in the detached --head-joint replay",
    )
    bmm.add_argument(
        "--adds-check",
        action="store_true",
        help="compare ordered FP32 attention adds with real upstream gradients",
    )
    bmm.add_argument(
        "--gate-parity",
        action="store_true",
        help="Verify BF16 gate fusion outputs and both gradients at every live call",
    )
    bmm.add_argument(
        "--gate-check",
        action="store_true",
        help="Observe large SiLU products and replayed gradient layouts on eight ranks",
    )
    bmm.add_argument(
        "--aux-overlap",
        action="store_true",
        help="Compare a side-stream replay with the original post-rollout call",
    )
    bmm.add_argument(
        "--tpf-joint-check",
        action="store_true",
        help="Compare 9553 forward and backward kernels on every eligible live call",
    )
    bmm.add_argument(
        "--slot-check",
        action="store_true",
        help="Observe 32 retained attention slots and exact replay on each of eight ranks",
    )
    p.add_argument(
        "--sdpa-upstream",
        action="store_true",
        help="Replay two actual upstream gradients per update with the bias-sdpa smoke",
    )
    p.add_argument(
        "--slot-inputs",
        action="store_true",
        help="Compare packed attention inputs byte for byte with --slot-check",
    )
    bmm.add_argument(
        "--residual-check",
        action="store_true",
        help="Check BF16 residual fusion and checkpoint replay across all eight ranks",
    )
    bmm.add_argument(
        "--bmm-probe",
        action="store_true",
        help="Observe the rank-zero BMM layouts during step 203 of a compiled smoke",
    )
    bmm.add_argument(
        "--bmm-pack-check",
        action="store_true",
        help="Check exact BMM packing and product parity for all five smoke updates",
    )
    screens.add_argument(
        "--zip-receiver-pair",
        action="store_true",
        help="Compare two 384-token S01 handoffs with --zip-wide-12 on both jobs",
    )
    p.add_argument(
        "--zip-gc-observe",
        action="store_true",
        help="Record trainer GC and host synchronization times on both depth-12 receiver arms",
    )
    p.add_argument(
        "--zip-gc-clean",
        action="store_true",
        help="Time collection scheduling. Use --receiver-first for schedule first",
    )
    p.add_argument(
        "--zip-gc-freeze",
        action="store_true",
        help="Test freezing warm objects between the common step 220 and 400 drains with --zip-gc-clean",
    )
    p.add_argument(
        "--zip-gc-schedule",
        action="store_true",
        help="Measure common trainer collection points with two background receivers",
    )
    p.add_argument(
        "--receiver-first",
        action="store_true",
        help="Schedule the background receiver first for --zip-receiver-pair on --node worker-N",
    )
    screens.add_argument(
        "--zip-suffix-pair",
        action="store_true",
        help="Retain the last 16 blocks at 384 with synchronous S01 --zip-wide-12",
    )
    screens.add_argument(
        "--zip-index-pair",
        action="store_true",
        help="Compare ordered indexing at 384 on two S01 --zip-wide-12 jobs",
    )
    screens.add_argument(
        "--zip-reuse-pair",
        action="store_true",
        help="Compare eager loss reuse at 384 with shared delivery and scheduled collection",
    )
    p.add_argument(
        "--reuse-first",
        action="store_true",
        help="Run the reuse job first in --zip-reuse-pair",
    )
    p.add_argument(
        "--zip-suffix-receiver",
        action="store_true",
        help="Use background receipt on both jobs of --zip-suffix-pair",
    )
    p.add_argument(
        "--zip-suffix-gc",
        action="store_true",
        help="Schedule identical collections in both background retention jobs",
    )
    p.add_argument(
        "--zip-suffix-phases",
        action="store_true",
        help="Observe updates 221–400 on both --zip-suffix-gc jobs, control first",
    )
    p.add_argument(
        "--suffix-first",
        action="store_true",
        help="Schedule retention first for --zip-suffix-receiver on --node worker-N",
    )
    p.add_argument(
        "--zip-index-receiver",
        action="store_true",
        help="Use background receipt on both jobs of --zip-index-pair",
    )
    p.add_argument(
        "--index-first",
        action="store_true",
        help="Schedule ordered indexing first for --zip-index-receiver on --node worker-N",
    )
    screens.add_argument(
        "--zip-norm-pair",
        action="store_true",
        help="Compare ordered BF16 normalization at 384 on two synchronous S01 --zip-wide-12 jobs",
    )
    screens.add_argument(
        "--zip16-pair",
        action="store_true",
        help="Compare two synchronous decoders at depth 12 on two full hosts",
    )
    p.add_argument(
        "--zip16-receive",
        action="store_true",
        help="Fix the decoder and vary only CPU handoff with --zip16-pair",
    )
    p.add_argument(
        "--zip16-bounded",
        action="store_true",
        help="Use the bounded reader in both --zip16-receive arms",
    )
    p.add_argument(
        "--zip16-depth-pair",
        action="store_true",
        help="Compare bounded background delivery at depths 16 then 12 on two hosts",
    )
    p.add_argument(
        "--decoder-first",
        action="store_true",
        help="Repeat the two-host decoder trial in the opposite order",
    )
    p.add_argument(
        "--threaded-receive",
        action="store_true",
        help="Use one background IPC receiver during the 1×8 phase probe",
    )
    screens.add_argument(
        "--candidate-markers",
        action="store_true",
        help="Record host markers across 200 audited candidate updates on one node",
    )
    screens.add_argument(
        "--reduce-memory",
        action="store_true",
        help="Audit five 768 updates on 1×8 or 2×4 cuEq, or 1×8 native, with memory records at gradient sums",
    )
    screens.add_argument(
        "--placement-only",
        action="store_true",
        help="One monitored depth-8 continuation on 2×8 or 4×4 with an audited 16-rank parent",
    )
    p.add_argument(
        "--measure-gc",
        action="store_true",
        help="Observe cyclic GC on trainer ranks during a graph-loop marker run",
    )
    p.add_argument(
        "--measure-handoff",
        action="store_true",
        help="Time the trainer's CPU queue and shared storage transfers inside candidate markers",
    )
    p.add_argument(
        "--shared-readinto",
        action="store_true",
        help="Apply the verified bounded ZIP reader to all arms at depth 8 or graph-loop at depth 12",
    )
    p.add_argument(
        "--release-first",
        action="store_true",
        help="Only in the native memory diagnostic, release unused cache once under pressure",
    )
    screens.add_argument(
        "--screen",
        action="store_true",
        help="Only native and candidate. Defaults to one evaluation seed.",
    )
    screens.add_argument(
        "--matched-screen",
        action="store_true",
        help="Native, stock candidate backend and candidate. Defaults to one evaluation seed.",
    )
    p.add_argument(
        "--profile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Replay native and candidate under Nsight after training (default on for full suites, off for screens)",
    )
    args = p.parse_args()
    if args.reuse_first and not args.zip_reuse_pair:
        p.error("--reuse-first requires --zip-reuse-pair")
    if args.zip_reuse_pair:
        if (
            not args.zip_wide_12
            or args.zip_suffix_receiver
            or args.zip_suffix_gc
            or args.zip_suffix_phases
            or args.suffix_first
        ):
            p.error("--zip-reuse-pair needs --zip-wide-12 without retention options")
        # Reuse the scheduled pair's delivery and launch order. Only the
        # candidate loss changes. Both jobs recompute all trunk blocks.
        args.zip_suffix_pair = args.zip_suffix_receiver = args.zip_suffix_gc = True
        args.suffix_first = args.reuse_first
    if args.sdpa_upstream and (
        args.experiment != "bias-sdpa" or not args.candidate_smoke
    ):
        p.error("--sdpa-upstream requires --experiment bias-sdpa --candidate-smoke")
    if args.slot_inputs and not args.slot_check:
        p.error("--slot-inputs requires --slot-check")
    zip_comparison = args.zip_stream or args.zip_wide_12
    if args.zip_gc_freeze and not args.zip_gc_clean:
        p.error("--zip-gc-freeze requires --zip-gc-clean")
    if args.zip_gc_clean and (
        not args.zip_receiver_pair
        or args.turbo_smoke
        or args.zip_gc_observe
        or args.zip_gc_schedule
        or not re.fullmatch(r"worker-([0-9]|10)", args.node)
    ):
        p.error("--zip-gc-clean needs --zip-receiver-pair and one idle worker")
    if args.zip_gc_schedule and (
        not args.zip_receiver_pair
        or args.receiver_first
        or args.zip_gc_observe
        or not re.fullmatch(r"worker-[0-9]+", args.node)
    ):
        p.error("--zip-gc-schedule requires --zip-receiver-pair and --node worker-N")
    if args.zip_gc_observe and (not args.zip_receiver_pair or args.receiver_first):
        p.error("--zip-gc-observe requires a synchronous-first --zip-receiver-pair")
    if args.receiver_first and (
        not args.zip_receiver_pair
        or args.turbo_smoke
        or not re.fullmatch(r"worker-[0-9]+", args.node)
    ):
        p.error("--receiver-first requires --zip-receiver-pair and --node worker-N")
    if args.zip_receiver_pair and not args.zip_wide_12:
        p.error("--zip-receiver-pair requires S01 --zip-wide-12 --pairs 1")
    if args.zip_suffix_pair and not args.zip_wide_12:
        p.error("--zip-suffix-pair requires S01 --zip-wide-12 --pairs 1")
    if args.zip_suffix_receiver and not args.zip_suffix_pair:
        p.error("--zip-suffix-receiver requires a clean --zip-suffix-pair")
    if args.zip_suffix_gc and (
        not args.zip_suffix_receiver
        or args.turbo_smoke
        or not re.fullmatch(r"worker-([0-9]|10)", args.node)
    ):
        p.error("--zip-suffix-gc requires --zip-suffix-receiver and one worker")
    if args.zip_suffix_phases and (not args.zip_suffix_gc or args.suffix_first):
        p.error("--zip-suffix-phases requires --zip-suffix-gc in control-first order")
    if args.suffix_first and (
        not args.zip_suffix_receiver
        or args.turbo_smoke
        or not re.fullmatch(r"worker-[0-9]+", args.node)
    ):
        p.error("--suffix-first requires --zip-suffix-receiver and --node worker-N")
    if args.zip_index_pair and not args.zip_wide_12:
        p.error("--zip-index-pair requires S01 --zip-wide-12 --pairs 1")
    if args.zip_index_receiver and (not args.zip_index_pair or args.turbo_smoke):
        p.error("--zip-index-receiver requires a clean --zip-index-pair")
    if args.index_first and (
        not args.zip_index_receiver or not re.fullmatch(r"worker-[0-9]+", args.node)
    ):
        p.error("--index-first requires --zip-index-receiver and --node worker-N")
    if args.zip_norm_pair and not args.zip_wide_12:
        p.error("--zip-norm-pair requires S01 --zip-wide-12 --pairs 1")
    if args.zip16_receive and not args.zip16_pair:
        p.error("--zip16-receive requires --zip16-pair")
    if args.zip16_bounded and not args.zip16_receive:
        p.error("--zip16-bounded requires --zip16-receive")
    if args.zip16_depth_pair and not args.zip16_bounded:
        p.error("--zip16-depth-pair requires --zip16-bounded")
    if args.decoder_first and (not args.zip16_pair or args.zip16_receive):
        p.error("--decoder-first requires the synchronous --zip16-pair")
    if args.zip16_pair and (
        not args.zip_wide_12
        or args.parent_job != 8433
        or args.audit_job != 8431
        or args.node.count(",") != 1
    ):
        p.error(
            "--zip16-pair requires two full nodes, --zip-wide-12 and parent/audit 8433/8431"
        )
    if zip_comparison:
        single = (
            args.zip_receiver_pair
            or args.zip_index_pair
            or args.zip_suffix_pair
            or args.zip_norm_pair
            or args.zip16_pair
        )
        rounds = 1 if single else 3
        if (
            args.case != "S01"
            or args.pairs != rounds
            or args.base != BASE
            or args.turbo_runtime not in (None, 8399)
            or args.train_seed != 42
            or args.per_node != 8
            or ("," in args.node and not args.zip16_pair)
            or any(
                (
                    args.expandable,
                    args.shared_readinto,
                    args.shared_graph_loop,
                    args.experiment,
                    args.reference_prefetch,
                    args.shared_prefetch,
                )
            )
        ):
            option = "--zip-wide-12" if args.zip_wide_12 else "--zip-stream"
            layout = "two full nodes" if args.zip16_pair else "a single full node"
            p.error(f"{option} requires S01 --pairs {rounds} and {layout}")
        args.turbo_runtime = 8399
    if args.shared_graph_loop:
        if (
            args.case != "S01"
            or args.reference_prefetch != 8
            or args.experiment != "prefetch-12"
            or args.pairs != 3
            or args.base != BASE
            or args.turbo_runtime not in (None, 8399)
            or args.expandable
            or args.shared_readinto
        ):
            p.error(
                "--shared-graph-loop requires S01 --reference-prefetch 8 "
                "--experiment prefetch-12 --pairs 3 with the original runtime 8399"
            )
        args.turbo_runtime = 8399
    if args.also_cueq and not (
        args.matched_screen
        and args.case == "suite"
        and args.candidate_backend == "turbo"
    ):
        p.error("--also-cueq requires a matched TPF both screen")
    if args.reference_prefetch and (
        args.case != "S01" or args.experiment != PREFETCH_PAIRS[args.reference_prefetch]
    ):
        p.error(
            f"--reference-prefetch {args.reference_prefetch} requires S01 "
            f"--experiment {PREFETCH_PAIRS[args.reference_prefetch]}"
        )
    if args.shared_prefetch is not None and (
        args.case != "suite"
        or not args.experiment
        or args.experiment.startswith("prefetch-")
        or args.turbo_smoke
    ):
        p.error("--shared-prefetch requires a non-prefetch suite experiment")
    if args.candidate_nsys:
        diagnostic = "candidate-nsys"
    elif args.candidate_phases:
        diagnostic = "candidate-phases"
    elif args.scale_after:
        diagnostic = "candidate-scale"
    elif args.candidate_markers:
        diagnostic = "candidate-markers"
    elif args.candidate_smoke or args.reduce_memory:
        diagnostic = "candidate-smoke"
    else:
        diagnostic = None
    if args.candidate_nsys and (
        args.experiment != "graph-loop"
        or args.base != BASE
        or args.candidate_backend != "cueq"
        or args.turbo_runtime != 8399
        or not args.shared_readinto
        or args.shared_prefetch != 8
        or args.per_node != 8
        or args.expandable
        or args.expect_call
    ):
        p.error(
            "--candidate-nsys requires 1×8 graph-loop, cuEq, runtime 8399, --shared-readinto and --shared-prefetch 8"
        )
    if args.shared_readinto and (
        not reader_depth(args.experiment, args.shared_prefetch)
        or args.turbo_runtime != 8399
        or args.experiment in ("msa-parallel", "msa-readinto", "pack-readinto")
    ):
        p.error(
            "--shared-readinto needs runtime 8399 and an independent experiment at depth 8, or graph-loop at depth 12"
        )
    if args.release_first and (
        not args.reduce_memory or args.candidate_backend != "native"
    ):
        p.error("--release-first requires --reduce-memory and native dispatch")
    if args.reduce_memory and (
        args.crop != 768
        or (len(args.node.split(",")), args.per_node) not in ((1, 8), (2, 4))
        or args.node == "auto"
        or args.experiment != "prefetch-8"
        or args.candidate_backend not in ("cueq", "native")
        or (
            args.candidate_backend == "native"
            and args.per_node != 8
            and not args.release_first
        )
        or args.turbo_runtime != 8399
        or args.expandable
        or args.base != BASE
        or args.expect_call
    ):
        p.error(
            "--reduce-memory needs explicit 1×8 or 2×4, cuEq or native, 768, prefetch-8, runtime 8399 and --release-first for 2×4 native"
        )
    if args.measure_handoff and (
        not args.candidate_markers
        or args.candidate_backend != "cueq"
        or not (args.experiment == "prefetch-8" or args.shared_prefetch == 8)
    ):
        p.error("--measure-handoff requires cuEq candidate markers at depth 8")
    if args.measure_gc and (
        not args.candidate_markers
        or args.experiment != "graph-loop"
        or args.shared_prefetch != 8
        or args.measure_handoff
    ):
        p.error("--measure-gc requires separate graph-loop markers at depth 8")
    hybrid_smoke = args.candidate_smoke and args.experiment in HYBRID_TRIALS
    if args.experiment == "stack-loop" and (
        not args.matched_screen
        or args.seeds != 5
        or args.pairs != 1
        or args.candidate_smoke
        or args.expandable
        or tuple(args.expect_call) not in ((), (PREP_CALL, CHUNK_CALL, CLIP_CALL))
        or args.name not in (None, "stack-loop")
    ):
        p.error("stack-loop requires a single --matched-screen with --seeds 5")
    if args.adds_control and not args.adds_check:
        p.error("--adds-control requires --adds-check")
    if args.softmax_check and not args.adds_control:
        p.error("--softmax-check requires --adds-check --adds-control")
    if args.head_joint and not args.head_check:
        p.error("--head-joint requires --head-check")
    if args.output_leaf_check and not args.head_joint:
        p.error("--output-leaf-check requires --head-check --head-joint")
    chunk_smoke = args.candidate_smoke and args.experiment in CHUNK_TRIALS
    if (
        args.bmm_probe
        or args.bmm_pack_check
        or args.residual_check
        or args.adds_check
        or args.head_check
        or args.gate_parity
        or args.gate_check
        or args.tpf_joint_check
        or args.aux_overlap
        or args.slot_check
        or args.stack_index_check
    ) and (
        not args.candidate_smoke
        or args.experiment != "stack-compile"
        or args.stack_loop
        or args.stack16
        or args.expect_call
        or args.name
        or args.profile is not None
    ):
        p.error(
            "Kernel checks require --experiment stack-compile --candidate-smoke only"
        )
    if args.stack_loop and (
        not args.candidate_smoke
        or args.experiment != "stack-compile"
        or args.expect_call
        or args.name
        or args.profile is not None
    ):
        p.error(
            "--stack-loop requires --experiment stack-compile --candidate-smoke only"
        )
    if args.stack_softmax and not args.stack_adds_pair:
        p.error("--stack-softmax requires --stack-adds-pair")
    if args.receiver_loop and not (args.receiver_pair or args.stack_adds_pair):
        p.error("--receiver-loop requires --receiver-pair or --stack-adds-pair")
    stack_probe = (
        args.candidate_phases
        or args.stack_placement
        or args.receiver_pair
        or args.bmm_pair
        or args.stack_index_pair
        or args.stack_optimizer_pair
        or args.stack_adds_pair
        or args.stack_joint_pair
        or args.stack_head_pair
        or args.residual_pair
        or args.gate_pair
    )
    if stack_probe and (
        args.experiment != "stack-compile"
        or args.expect_call
        or args.name
        or args.profile is not None
    ):
        p.error(
            "The phase, placement and receiver jobs require the isolated stack-compile experiment"
        )
    # Only these compiled probes may change the placement. The common node
    # checks below also require two distinct, explicitly named hosts.
    stack_layout = (len(args.node.split(",")), args.per_node)
    if args.scale_after is not None and (not args.stack16 or not args.scale_after):
        p.error("--scale-after needs --stack-16 and a verified smoke run")
    if args.stack_16_delivery and (not args.stack16 or not args.scale_after):
        p.error("--stack-16-delivery requires --stack-16 and --scale-after")
    if args.optimizer_after is not None and not args.stack_16_optimizer:
        p.error("--optimizer-after requires --stack-16-optimizer")
    if args.stack_16_optimizer and (
        not args.stack16
        or args.stack_16_delivery
        or (args.candidate_smoke and args.optimizer_after is not None)
        or (
            not args.candidate_smoke and not (args.optimizer_after and args.scale_after)
        )
    ):
        p.error(
            "Use --stack-16 --stack-16-optimizer with either --candidate-smoke "
            "or both --scale-after and --optimizer-after"
        )
    if args.stack16 and (
        diagnostic not in ("candidate-smoke", "candidate-scale")
        or args.experiment != "stack-compile"
        or args.stack_loop
        or args.reduce_memory
        or stack_layout != (2, 8)
        or args.parent_job != 8433
        or args.audit_job != 8432
        or args.expect_call
        or args.name
        or args.profile is not None
    ):
        p.error(
            "--stack-16 requires a 2×8 stack-compile smoke or --scale-after, parent 8433 and audit 8432"
        )
    if args.graph_reuse_smoke and (
        not args.candidate_smoke
        or args.experiment != "graph-loop"
        or stack_layout != (1, 8)
        or args.shared_prefetch != 12
        or not args.shared_readinto
        or args.graph_norm_smoke
        or args.expect_call
        or args.name
        or args.expandable
    ):
        p.error("--graph-reuse-smoke requires an isolated graph-loop smoke at depth 12")
    if args.graph_norm_smoke and (
        not args.candidate_smoke
        or args.experiment != "graph-loop"
        or stack_layout != (1, 8)
        or args.shared_prefetch != 12
        or args.expect_call
        or args.name
        or args.expandable
    ):
        p.error(
            "--graph-norm-smoke requires one graph-loop --candidate-smoke at depth 12"
        )
    if args.phase_kernels and (
        not args.candidate_phases or stack_layout != (1, 8) or args.threaded_receive
    ):
        p.error("--phase-kernels requires --candidate-phases only on one node")
    if args.threaded_receive and (not args.candidate_phases or stack_layout != (1, 8)):
        p.error("--threaded-receive requires --candidate-phases on one node")
    if args.aux_queue and not args.threaded_receive:
        p.error("--aux-queue requires --candidate-phases with --threaded-receive")
    if args.slot_window and (
        not args.candidate_phases
        or stack_layout != (1, 8)
        or args.threaded_receive
        or args.phase_kernels
    ):
        p.error("--slot-window requires --candidate-phases alone on one node")
    if args.receiver_pair and (stack_layout != (1, 8) or args.pairs != 1 or args.seeds):
        p.error("--receiver-pair requires a single 1×8 pair without evaluation")
    if args.gate_pair and (stack_layout != (1, 8) or args.pairs != 1 or args.seeds):
        p.error("--gate-pair requires a single 1×8 pair without evaluation")
    if args.residual_pair and (stack_layout != (1, 8) or args.pairs != 1 or args.seeds):
        p.error("--residual-pair requires a single 1×8 pair without evaluation")
    if (
        args.stack_optimizer_pair
        or args.stack_adds_pair
        or args.stack_head_pair
        or args.stack_joint_pair
    ) and (
        stack_layout != (1, 8)
        or args.pairs != 1
        or args.seeds
        or not re.fullmatch(r"worker-([0-9]|10)", args.node)
    ):
        p.error("The timing pair requires one 1×8 worker and no evaluation")
    if args.stack_index_pair and (
        stack_layout != (1, 8)
        or args.pairs != 1
        or args.seeds
        or args.stack_index_check
        or not re.fullmatch(r"worker-[0-9]+", args.node)
    ):
        p.error(
            "--stack-index-pair requires a single 1×8 pair on --node worker-N without evaluation"
        )
    if args.bmm_pair and (stack_layout != (1, 8) or args.pairs != 1 or args.seeds):
        p.error("--bmm-pair requires a single 1×8 pair without evaluation")
    if args.stack_placement and (
        stack_layout != (2, 4) or args.pairs != 1 or args.seeds
    ):
        p.error("--stack-placement requires one 2×4 job without evaluation")
    valid_stack_layout = (
        args.stack16
        or stack_layout == (1, 8)
        or (stack_probe and stack_layout == (2, 4))
    )
    if args.experiment in CHUNK_TRIALS and (
        args.case != "suite"
        or args.crop != 768
        or args.base != BASE
        or args.train_seed != 42
        or not valid_stack_layout
        or args.shared_prefetch != 8
        or args.shared_readinto
        or args.expandable
        or args.candidate_backend
        != ("turbo" if args.experiment in STACK_TRIALS else "cueq")
        or args.turbo_runtime != 8399
        or args.profile
        or args.candidate_markers
        or not (chunk_smoke or args.matched_screen or stack_probe or args.stack16)
    ):
        p.error(
            f"{args.experiment} requires a 768-token depth-8 diagnostic or matched screen "
            "on 1×8 GPUs, or --candidate-phases or --stack-placement on 2×4"
        )
    graph_prefix = (
        args.candidate_smoke and args.experiment == "graph-loop" and "," in args.node
    )
    if graph_prefix and (
        len(args.node.split(",")) != 2
        or args.per_node != 8
        or args.crop not in (None, 384)
        or args.parent_job != 8433
        or args.audit_job != 8431
        or args.base != BASE
        or args.expect_call
        or args.expandable
    ):
        p.error(
            "2×8 graph-loop smoke requires the original 384 parent 8433 and audit 8431"
        )
    if args.experiment in BIAS_TRIALS and (
        args.crop != 768 or args.expandable or args.profile
    ):
        p.error(f"{args.experiment} requires the unprofiled 768-token hybrid setup")
    if args.experiment in HYBRID_TRIALS and (
        args.case != "suite"
        or args.crop not in NORM_REFERENCES
        or args.base != BASE
        or args.train_seed != 42
        or not valid_stack_layout
        or args.candidate_backend != "turbo"
        or args.turbo_runtime != 8399
        or args.shared_prefetch != 8
        or args.shared_readinto
        or args.candidate_markers
        or not (hybrid_smoke or args.matched_screen or stack_probe or args.stack16)
    ):
        p.error(
            f"{args.experiment} requires a 640 or 768 single-node hybrid screen or smoke, "
            "runtime 8399, --candidate-backend turbo and --shared-prefetch 8"
        )
    if diagnostic and (
        args.case != "suite"
        or args.turbo_smoke
        or not args.experiment
        or args.pairs != 1
        or args.seeds
        or args.profile
        or args.train_seed != 42
        or not args.reduce_memory
        and not hybrid_smoke
        and not chunk_smoke
        and not args.candidate_phases
        and not args.stack16
        and not graph_prefix
        and (args.crop not in (None, 384) or "," in args.node)
    ):
        if args.reduce_memory:
            p.error(
                "--reduce-memory requires a single unprofiled diagnostic at seed 42"
            )
        p.error(
            f"--{diagnostic} requires a single 384-token suite experiment at seed 42"
        )
    if args.matched_screen and args.candidate_backend in (None, "native"):
        p.error("--matched-screen needs a non-native --candidate-backend")
    if args.experiment:
        if args.turbo_smoke or args.expect_compiled_triangles:
            p.error(
                "Bundled experiments cannot be combined with smoke or compile checks"
            )
        if args.case == "suite":
            args.name = args.name or args.experiment
            if args.experiment == "group-index":
                call = INDEX_CALL
                if call not in args.expect_call:
                    args.expect_call.append(call)
            if args.experiment == "loss-reuse":
                call = "openfold3.core.loss.diffusion:_prepare_lddt_reuse"
                if call not in args.expect_call:
                    args.expect_call.append(call)
            if (
                args.experiment in ("grad-foreach", "grad-loop", "graph-loop")
                and CLIP_CALL not in args.expect_call
            ):
                args.expect_call.append(CLIP_CALL)
            if args.experiment == "rollout-bias":
                call = "openfold3.core.model.layers.diffusion_transformer:DiffusionTransformer.prepare_pair_bias_cache"
                if call not in args.expect_call:
                    args.expect_call.append(call)
            if args.experiment in ("rollout-graph", "graph-loop"):
                call = (
                    "openfold3.core.model.structure.diffusion_module:_TokenReplay.run"
                )
                if call not in args.expect_call:
                    args.expect_call.append(call)
        if args.experiment in ("graph-loop", "group-index") and (
            args.case != "suite"
            or args.candidate_backend != "cueq"
            or args.crop not in (None, 384)
            or not args.shared_readinto
        ):
            p.error(f"{args.experiment} requires 384-token cuEq with --shared-readinto")
        if args.experiment == "ckpt-suffix" and (
            args.case != "suite"
            or args.candidate_backend != "cueq"
            or args.crop not in (None, 384)
        ):
            p.error("Checkpoint suffix requires the 384-token cuEq suite")
        if args.experiment == "packed-qkv":
            if args.case != "suite" or args.candidate_backend not in (
                "turbo",
                "turboatt",
            ):
                p.error(
                    "Packed QKV needs a suite with --candidate-backend turbo or turboatt"
                )
            call = "openfold3.core.model.layers.triangular_attention:PackedTriangleAttention._packed_qkv"
            if call not in args.expect_call:
                args.expect_call.append(call)
        if args.experiment == "hybrid-attn" and (
            args.case != "suite" or args.candidate_backend != "turbo"
        ):
            p.error("Hybrid attention requires the suite and --candidate-backend turbo")
    if args.profile is not None and (args.case != "suite" or args.turbo_smoke):
        p.error("--profile is for training suites only")
    short = args.screen or args.matched_screen
    if short or args.name or args.expect_call or args.expect_compiled_triangles:
        if args.case != "suite" or args.turbo_smoke:
            p.error("Candidate checks require suite mode")
        if args.name is not None and not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,13}", args.name
        ):
            p.error(
                "Use a candidate name of 1–14 letters, digits, underscores, dots or hyphens"
            )
        if args.expect_compiled_triangles and args.candidate_backend not in (
            None,
            "native",
        ):
            p.error("Compiled triangle example requires native dispatch")
        for call in args.expect_call:
            if (
                not re.fullmatch(
                    r"openfold3(?:\.[a-zA-Z_]\w*)+:[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)?",
                    call,
                )
                or "__" in call
            ):
                p.error(
                    "Use openfold3.module:function or openfold3.module:Class.method"
                )
    if args.turbo_smoke and (
        not args.turbo_runtime
        or args.pairs != 1
        or args.seeds
        or args.candidate_backend
    ):
        p.error("--turbo-smoke requires --turbo-runtime and no comparison options")
    if args.turbo_runtime is not None and (
        (args.case != "suite" and not (args.shared_graph_loop or zip_comparison))
        or args.turbo_runtime < 1
    ):
        p.error("--turbo-runtime requires a positive runtime job number and the suite")
    if (args.candidate_backend or "").startswith("turbo") and not args.turbo_runtime:
        p.error("TurboPairFormer needs --turbo-runtime")
    if args.case == "suite" and args.pairs == 0:
        p.error("The suite needs at least one clean round")
    if args.case != "suite" and (args.crop or args.seeds or args.candidate_backend):
        p.error("--crop, --seeds and --candidate-backend require the suite")
    os.umask(0o077)
    hosts = args.node.split(",")
    nodes = len(hosts)
    world = nodes * args.per_node
    if args.placement_only and (
        args.case != "suite"
        or args.experiment != "prefetch-8"
        or args.candidate_backend != "cueq"
        or args.turbo_runtime != 8399
        or args.pairs != 1
        or args.seeds
        or args.expect_call
        or args.expandable
        or args.crop not in (None, 384)
        or args.train_seed != 42
        or args.profile
        or (nodes, args.per_node) not in ((2, 8), (4, 4))
        or args.base != BASE
    ):
        p.error(
            "--placement-only requires 16 ranks, cuEq, prefetch-8 and runtime 8399 at 384"
        )
    if not 0 <= args.train_seed < 2**32 or (world != 16 and args.train_seed != 42):
        p.error("Custom training seed needs a matching 16-rank parent and audits")
    if (
        (nodes > 2 and not args.placement_only)
        or len(set(hosts)) != nodes
        or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", h) for h in hosts)
    ):
        p.error("Specify one or two distinct nodes")
    if (
        world < 8
        or nodes > 1
        and (
            (args.case != "suite" and not args.zip16_pair)
            or args.turbo_smoke
            or "auto" in hosts
        )
    ):
        p.error("Use one full node or two explicit nodes for a suite")
    for job in (args.parent_job, args.audit_job):
        if (job is not None) != (world == 16) or job is not None and job < 1:
            p.error("Supply --parent-job and --audit-job only and always for 16 GPUs")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plan = prepare(
            root,
            args.case,
            args.base,
            args.pairs,
            args.crop or 384,
            args.seeds or (1 if short else 5),
            args.candidate_backend or "native",
            args.turbo_runtime,
            args.name,
            args.expect_call,
            args.expect_compiled_triangles,
            args.screen,
            args.experiment,
            args.matched_screen,
            args.shared_prefetch,
            args.reference_prefetch,
            args.also_cueq,
            args.shared_readinto,
            args.shared_graph_loop,
            args.zip_stream,
            args.zip_wide_12,
            args.candidate_phases,
            args.stack_loop,
            args.threaded_receive,
            args.receiver_pair
            or args.stack_optimizer_pair
            or args.stack_adds_pair
            or args.stack_joint_pair
            or args.stack_head_pair,
            args.zip_receiver_pair,
            args.phase_kernels,
            args.zip_index_pair,
            args.graph_norm_smoke,
            args.stack16,
            args.zip_norm_pair,
            args.zip16_pair,
            receiver_first=args.receiver_first,
            receiver_loop=args.receiver_loop or args.stack_optimizer_pair,
            bmm_probe=args.bmm_probe,
            bmm_pack_check=args.bmm_pack_check,
            bmm_pair=args.bmm_pair,
            gate_pair=args.gate_pair,
            residual_pair=args.residual_pair,
            residual_check=args.residual_check,
            adds_check=args.adds_check,
            head_check=args.head_check,
            head_joint=args.head_joint,
            adds_control=args.adds_control,
            gate_parity=args.gate_parity,
            gate_check=args.gate_check,
            tpf_joint_check=args.tpf_joint_check,
            aux_overlap=args.aux_overlap,
            slot_check=args.slot_check,
            slot_inputs=args.slot_inputs,
            sdpa_upstream=args.sdpa_upstream,
            zip_suffix_pair=args.zip_suffix_pair,
            zip_reuse_pair=args.zip_reuse_pair,
            zip_suffix_receiver=args.zip_suffix_receiver,
            zip_suffix_gc=args.zip_suffix_gc,
            suffix_first=args.suffix_first,
            zip_gc_observe=args.zip_gc_observe,
            zip_gc_schedule=args.zip_gc_schedule,
            zip_gc_clean=args.zip_gc_clean,
            zip_index_receiver=args.zip_index_receiver,
            index_first=args.index_first,
            slot_window=args.slot_window,
            aux_queue=args.aux_queue,
            stack_index_check=args.stack_index_check or args.stack_index_pair,
        )
        plan.update(nodes=nodes, per_node=args.per_node, train_seed=args.train_seed)
        if world == 16:
            plan.update(parent_job=args.parent_job, audit_job=args.audit_job)
        if args.zip_receiver_pair:
            if __package__:
                from scripts.openbind.profiling import zip_receive
            else:
                import zip_receive

            zip_receive.validate_plan(plan)
            if args.zip_gc_freeze:
                if __package__:
                    from scripts.openbind.profiling import zip_freeze_pair
                else:
                    import zip_freeze_pair

                zip_freeze_pair.adapt(root, plan)
        elif args.zip_index_pair:
            if __package__:
                from scripts.openbind.profiling import zip_index
            else:
                import zip_index

            zip_index.validate_plan(plan, receiver=args.zip_index_receiver)
        elif args.zip_reuse_pair:
            if __package__:
                from scripts.openbind.profiling import zip_reuse_pair
            else:
                import zip_reuse_pair

            zip_reuse_pair.adapt(root, plan)
        elif args.zip_suffix_pair:
            if __package__:
                from scripts.openbind.profiling import zip_suffix
            else:
                import zip_suffix

            zip_suffix.validate_plan(plan, receiver=args.zip_suffix_receiver)
            if args.zip_suffix_phases:
                if __package__:
                    from scripts.openbind.profiling.zip_phase_prepare import adapt
                else:
                    from zip_phase_prepare import adapt

                adapt(root, plan)
        elif args.zip_norm_pair:
            if __package__:
                from scripts.openbind.profiling import zip_norm
            else:
                import zip_norm

            zip_norm.validate_plan(plan)
        elif args.zip16_pair:
            if __package__:
                from scripts.openbind.profiling import zip16_stage
            else:
                import zip16_stage

            zip16_stage.validate_plan(plan)
            if args.decoder_first:
                zip16_stage.decoder_first(root, plan)
            if args.zip16_depth_pair:
                if __package__:
                    from scripts.openbind.profiling.zip16_depth_prepare import adapt
                else:
                    from zip16_depth_prepare import adapt

                adapt(root, plan)
            elif args.zip16_receive:
                if __package__:
                    from scripts.openbind.profiling.zip16_receive_prepare import adapt
                else:
                    from zip16_receive_prepare import adapt

                if args.zip16_bounded:
                    adapt(root, plan, bounded=True)
                else:
                    adapt(root, plan)
        elif zip_comparison:
            if __package__:
                from scripts.openbind.profiling.zip_compare import validate_plan
            else:
                from zip_compare import validate_plan

            validate_plan(plan)
        elif args.shared_graph_loop:
            if __package__:
                from scripts.openbind.profiling.graph_depth import validate_plan
            else:
                from graph_depth import validate_plan

            validate_plan(plan)
        if args.placement_only:
            placement_plan(root, plan)
        elif args.stack_placement:
            stack_placement_plan(plan)
        elif args.receiver_pair:
            receiver_pair_plan(plan)
        elif args.stack_adds_pair and args.stack_softmax:
            if __package__:
                from scripts.openbind.profiling.stack_softmax_prepare import adapt
            else:
                from stack_softmax_prepare import adapt

            adapt(root, plan)
        elif args.stack_adds_pair:
            if __package__:
                from scripts.openbind.profiling.stack_adds_pair_prepare import adapt
            else:
                from stack_adds_pair_prepare import adapt

            adapt(root, plan)
        elif args.stack_joint_pair:
            if __package__:
                from scripts.openbind.profiling.stack_joint_pair import adapt
            else:
                from stack_joint_pair import adapt

            adapt(root, plan)
        elif args.stack_head_pair:
            if __package__:
                from scripts.openbind.profiling.stack_adds_pair_prepare import (
                    adapt_head,
                )
            else:
                from stack_adds_pair_prepare import adapt_head
            adapt_head(root, plan)
        elif args.stack_optimizer_pair:
            if __package__:
                from scripts.openbind.profiling.stack_optimizer_pair_prepare import (
                    adapt,
                )
            else:
                from stack_optimizer_pair_prepare import adapt

            adapt(root, plan)
        elif args.stack_index_pair:
            if __package__:
                from scripts.openbind.profiling.stack_index_pair_prepare import adapt
            else:
                from stack_index_pair_prepare import adapt

            adapt(root, plan)
        elif args.bmm_pair:
            bmm_pair_plan(plan)
        elif args.gate_pair:
            gate_pair_plan(plan)
        elif args.residual_pair:
            residual_pair_plan(plan)
        elif args.case == "suite" and not (args.turbo_smoke or diagnostic):
            plan["observe"] = 1
            plan["observation_hashes"] = True
            plan["curve_exports"] = True
            profile = not short if args.profile is None else args.profile
            if profile:
                plan["profiles"] = [
                    ["baseline", "native-profile", "nsys"],
                    ["candidate", "candidate-profile", "nsys"],
                ]
        if args.expandable:
            plan["expandable"] = True
        if diagnostic:
            if args.measure_handoff:
                plan["measure_handoff"] = True
            if args.measure_gc:
                plan["measure_gc"] = True
            if args.reduce_memory:
                plan["reduce_memory"] = True
                if args.release_first:
                    plan["release_first"] = True
            smoke = diagnostic == "candidate-smoke"
            plan.update(
                case=diagnostic,
                backend=plan["candidate_backend"],
                first=203 if smoke else 233,
                last=203 if smoke else 237,
                stop=205 if smoke else 400,
                jobs=[
                    [
                        "candidate",
                        diagnostic,
                        "nsys" if args.candidate_nsys else "markers",
                    ]
                ],
            )
            for field in ("pairs", "arms", "seeds"):
                plan.pop(field, None)
            if args.sdpa_upstream:
                validate_sdpa_upstream(plan)
            if graph_prefix:
                plan["graph_reference"] = GRAPH_REFERENCE
                validate_graph_prefix(plan)
            if args.candidate_nsys:
                plan.update(
                    stop=244,
                    cuda_graph_trace="node",
                    graph_probe_reference=GRAPH_PROBE_REFERENCE,
                )
                validate_graph_probe(plan)
            if args.candidate_phases:
                plan.update(
                    stop=244, observe=1, phase_probe_reference=PHASE_PROBE_REFERENCE
                )
                validate_phase_probe(plan)
            if args.stack_loop:
                validate_stack_loop(plan)
            if args.stack_index_check:
                validate_stack_index(plan)
            if args.bmm_probe or args.bmm_pack_check:
                validate_bmm_probe(plan)
            if args.residual_check:
                validate_residual_probe(plan)
            if args.head_check:
                validate_head(plan)
                if args.output_leaf_check:
                    if __package__:
                        from scripts.openbind.profiling.output_leaf_prepare import adapt
                    else:
                        from output_leaf_prepare import adapt

                    adapt(root, plan)
            if args.adds_check:
                validate_adds(plan)
                if args.softmax_check:
                    if __package__:
                        from scripts.openbind.profiling.softmax_prepare import adapt
                    else:
                        from softmax_prepare import adapt

                    adapt(root, plan)
            if args.gate_parity:
                validate_gate_trial(plan)
            if args.gate_check:
                validate_gate_probe(plan)
            if args.tpf_joint_check:
                validate_tpf_joint(plan)
            if args.aux_overlap:
                validate_aux_overlap(plan)
            if args.slot_check:
                validate_slot_probe(plan)
            if args.stack16:
                if args.scale_after:
                    plan.update(
                        observe=1,
                        jobs=[["candidate", "candidate-scale", "off"]],
                        stack16_smoke_reference=args.scale_after,
                    )
                validate_stack16(plan)
                if args.stack_16_optimizer and args.candidate_smoke:
                    if __package__:
                        from scripts.openbind.profiling import stack16_optimizer_smoke
                    else:
                        import stack16_optimizer_smoke

                    stack16_optimizer_smoke.adapt(root, plan)
                elif args.stack_16_delivery or args.stack_16_optimizer:
                    if __package__:
                        from scripts.openbind.profiling.stack16_delivery_prepare import (
                            adapt,
                        )
                    else:
                        from stack16_delivery_prepare import adapt

                    adapt(root, plan)
                    if args.stack_16_optimizer:
                        if __package__:
                            from scripts.openbind.profiling import (
                                stack16_optimizer_prepare,
                            )
                        else:
                            import stack16_optimizer_prepare

                        stack16_optimizer_prepare.adapt(
                            root, plan, args.optimizer_after
                        )
        if args.turbo_smoke:
            plan.update(
                case="turbo-smoke",
                backend="turbo",
                first=203,
                last=203,
                stop=205,
                jobs=[["baseline", "smoke", "markers"]],
            )
            for field in ("candidate_backend", "pairs", "arms", "seeds"):
                del plan[field]
        if args.graph_norm_smoke:
            validate_norm384(plan)
        if args.graph_reuse_smoke:
            if __package__:
                from scripts.openbind.profiling.zip_reuse_prepare import adapt
            else:
                from zip_reuse_prepare import adapt

            adapt(root, plan)
        if args.experiment == "stack-loop":
            validate_stack_screen(plan)
        (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps(plan, indent=2), flush=True)
        with tempfile.TemporaryDirectory() as rehearsal:
            print("Local rehearsal with simulated job IDs", flush=True)
            dry = copytree(root, Path(rehearsal) / "trial", copy_function=os.link)
            subprocess.run(
                ["bash", str(dry / "run_pair.sh"), "dry"], cwd=dry, check=True
            )
        if not (args.submit or args.check):
            print("Local rehearsal only. No upload or job submission.")
            return
        if (
            not args.host
            or args.host.startswith("-")
            or not args.stage
            or not re.fullmatch(r"/[A-Za-z0-9_./-]+", args.stage)
        ):
            p.error("Set OF3_HOST and OF3_STAGE or supply --host and --stage")
        if (
            args.submit
            and not plan["changes"]
            # The independently validated decoder experiment changes the
            # worker route while pinning both model trees to the same digest.
            and not zip_comparison
            and not args.allow_identical
            and not args.turbo_smoke
        ):
            p.error(
                "No code changes. Use --allow-identical only to measure repeatability."
            )
        ssh = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            args.host,
        ]
        setup = (
            "set -euo pipefail; umask 077; cd "
            + shlex.quote(args.stage)
            + '; test -O pilot.env; set -a; source ./pilot.env >/dev/null; set +a; test "$PWD" = "$STAGE"; '
        )
        if args.turbo_runtime:
            setup += f"export RUNTIME={args.turbo_runtime}; "
            setup += """grep -Fxq 'turbopairformer==0.1.3.post1' "$STAGE/env/installed-$RUNTIME.txt" || { echo 'Select a TurboPairFormer runtime' >&2; exit 1; }; """
        if world == 16:
            setup += f"export PARENT=parent-native-384-{args.parent_job} AUDIT_{plan['crop']}=audit-{args.audit_job}; "
        if zip_comparison and not args.zip16_pair:
            setup += '[[ "$PARENT" = parent-cueq-384-8051 && "${AUDIT_384##*/}" = audit-8047 ]]; '
        if args.reduce_memory:
            # Reference for the input and schedule audit only. The original
            # single-node measurements cannot validate cross-node timing.
            setup += (
                '[[ "$PARENT" = parent-cueq-384-8051 && '
                '"${AUDIT_768##*/}" = audit-8050 && "$CUEQ_768" = compare-cueq-768-8058 ]]; '
                'export CONTROL_A="$CUEQ_768"; '
            )
        if (hybrid_smoke or chunk_smoke) and not args.stack16:
            audit_id, control_id = NORM_REFERENCES[args.crop]
            setup += (
                '[[ "$PARENT" = parent-cueq-384-8051 && '
                f'"${{AUDIT_{args.crop}##*/}}" = audit-{audit_id} && '
                f'"$CUEQ_{args.crop}" = compare-cueq-{args.crop}-{control_id} ]]; '
                f'export CONTROL_A="$CUEQ_{args.crop}"; '
            )
        control_check = (
            'test -s "$STAGE/runs/$CONTROL_A/metrics/rank-00000.jsonl"'
            if plan["case"] != "suite"
            else ""
        )
        audit_source = (HERE.parent / "check_audit.py").read_text()
        comparison = ""
        if args.candidate_nsys or stack_probe:
            probe = PHASE_PROBE_REFERENCE if stack_probe else GRAPH_PROBE_REFERENCE
            probe_audit = "AUDIT_768" if stack_probe else "AUDIT_384"
            probe_id = 8050 if stack_probe else 8047
            setup += (
                '[[ "$PARENT" = parent-cueq-384-8051 && '
                f'"${{{probe_audit}##*/}}" = audit-{probe_id} ]]; '
                f"export OF3_PROBE_REFERENCE={shlex.quote(probe)}; "
            )
            control_check = graph_probe_check(plan)
            comparison = f"""OF3_AUDIT_RANKS=8 python3 - "$dir" --compare "$STAGE/$OF3_PROBE_REFERENCE" <<'OF3_COMPARE' >/dev/null
{audit_source}
OF3_COMPARE"""
        if graph_prefix or args.stack16 or args.zip16_pair:
            setup += f"export OF3_GRAPH_REFERENCE={shlex.quote(GRAPH_REFERENCE)}; "
            control_check = f"""python3 - "$STAGE/$OF3_GRAPH_REFERENCE" "$STAGE/runs/$PARENT" <<'OF3_ARCHIVE'
import json, sys
from pathlib import Path
run, parent = map(Path, sys.argv[1:])
receipt = json.loads((run / "verified.json").read_text())
if (receipt["global_step"], receipt["next_epoch"], receipt["sha256"]) != (400, 2, "{GRAPH_REFERENCE_SHA256}"):
    raise ValueError("Wrong archived checkpoint for job 9007")
digest = json.loads((parent / "verified.json").read_text())["sha256"]
sources = [line.split("  ", 1)[0] for line in (run / "inputs.sha256").read_text().splitlines() if line.endswith(".ckpt")]
if sources != [digest]:
    raise ValueError("Wrong source checkpoint for job 9007")
OF3_ARCHIVE"""
            # --preflight exits after checking the parent. Separately compare
            # every archived rank and all 200 updates against the second epoch.
            schedule_audit = "$STAGE/audit-8431" if args.stack16 else "$dir"
            comparison = f"""OF3_AUDIT_RANKS=16 python3 - "{schedule_audit}" --compare "$STAGE/$OF3_GRAPH_REFERENCE" <<'OF3_COMPARE' >/dev/null
{audit_source}
OF3_COMPARE"""
            if args.scale_after:
                prior = shlex.quote(args.scale_after)
                setup += f"export OF3_SCALE_SMOKE={prior}; "
                control_check += '\ntest -s "$STAGE/$OF3_SCALE_SMOKE/dispatch.json"'
        check = f"""test -s "$STAGE/env/runtime-$RUNTIME.tar"
test -s "$STAGE/env/runtime-$RUNTIME.sha256"
test -s "$STAGE/pilot.verified"
test -s "$STAGE/pilot.sha256"
test -s "$STAGE/pilot/train_pdb_subset.yaml"
test -s "$STAGE/runs/$PARENT/checkpoints/last.ckpt"
test -s "$STAGE/runs/$PARENT/verified.json"
for rank in {{0..{world - 1}}}; do
    file=$(printf '%s/runs/%s/replay/epoch-00001/rank-%05d.pt' "$STAGE" "$PARENT" "$rank")
    test -s "$file" || {{ echo "Missing replay state for rank $rank" >&2; exit 1; }}
done
{control_check}
audit=AUDIT_{plan["crop"]}
dir=${{!audit}}
[[ $dir == /* ]] || dir="$STAGE/$dir"
test -d "$dir"
OF3_AUDIT_RANKS={world} python3 - "$dir" --preflight "$STAGE/runs/$PARENT" --crop {plan["crop"]} --seed {args.train_seed} <<'OF3_PREFLIGHT'
{audit_source}
OF3_PREFLIGHT
{comparison}
command -v sbatch >/dev/null
printf 'Stage prerequisites present. Idle H100 nodes: '
sinfo -p main -N -h -t idle -o '%N %G' | awk '/h100.*:8/ {{print $1}}' | sort -u | wc -l
"""
        result = subprocess.run(
            [*ssh, shlex.join(["bash", "-c", setup + check])], check=False
        )
        if result.returncode:
            p.error(
                "Remote preflight failed. Check parent, runtime, replay and audit inputs."
            )
        if args.check:
            return
        if (
            args.placement_only
            or args.reduce_memory
            or args.stack16
            or graph_prefix
            or args.zip16_pair
            or (
                (
                    args.candidate_nsys
                    or args.slot_window
                    or args.stack_index_check
                    or args.receiver_pair
                    or args.bmm_pair
                    or args.stack_index_pair
                    or args.stack_optimizer_pair
                    or args.stack_adds_pair
                    or args.stack_joint_pair
                    or args.stack_head_pair
                    or args.residual_pair
                    or args.gate_pair
                    or args.zip_receiver_pair
                    or args.zip_index_pair
                    or args.zip_suffix_pair
                    or args.zip_norm_pair
                )
                and args.node != "auto"
            )
        ):
            # Only use whole idle nodes at submission.
            setup += (
                "idle=$(sinfo -p main -N -h -t idle -o '%N %G' | "
                "awk '/h100.*:8/ {print $1}'); for h in "
                + shlex.join(hosts)
                + '; do grep -Fxq -- "$h" <<< "$idle" || '
                + "{ echo 'Placement unavailable' >&2; exit 1; }; done; "
            )
        script = (
            setup
            + """mkdir -p "$STAGE/profiling"
dest=$(mktemp -d "$STAGE/profiling/repeat-XXXXXXXX")
echo "Private experiment: $dest"
cd "$dest"
tar -xzf -
exec bash run_pair.sh submit """
            + shlex.quote(args.node)
        )
        with tempfile.TemporaryFile() as stream:
            with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as archive:
                archive.add(root, arcname=".")
            stream.seek(0)
            subprocess.run(
                [*ssh, shlex.join(["bash", "-c", script])], stdin=stream, check=True
            )


if __name__ == "__main__":
    main()
