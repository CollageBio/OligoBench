"""The discovery experiment: whole transcript, no binding-site filter.

What these pin is not that the code runs, but that the experiment stays the
experiment. Three settings define it -- the discovery prompt, `transcript` input
mode and the `full` row set -- and the failure mode worth guarding against is a
run where two of the three are set, which produces numbers, writes a CSV, and
answers a question nobody asked.

The other half is leakage. The whole claim of the discovery arm is that the
model was never told the oligonucleotide has a place on the transcript, so a
single sentence drifting into the prompt or the column glossary invalidates
every result the arm produces. Cheap to assert, expensive to notice later.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from oligobench.harness.manager import FeatureScriptTimeout, _time_limit
from oligobench.harness.prompts import (
    DISCOVERY_PROMPTS,
    FEATURE_DESIGN_PROMPT,
    PROMPT_REGISTRY,
    compose_prompt,
    feature_design_prompt,
)
from oligobench import config as C
from oligobench import site_discovery
from oligobench.rows import isoform_fasta, load_isoforms
from oligobench.llm_design import (
    COL_DOC,
    baseline_columns,
    check_discovery_config,
    dataset_description,
)

#: Words that would hand the model the finding the experiment is asking it for.
#: `complement` is deliberately absent: the opening sentence defines what an ASO
#: is, in both prompts, and that is a judgement call recorded in prompts.py --
#: the terms below are the ones that describe the SEARCH rather than the
#: molecule.
LEAK_WORDS = ("binding site", "binds", "bind ", "align", "alignment",
              "reverse complement", "revcomp", "search the transcript",
              "locate", "position of the aso", "where in it", "hybridis",
              "hybridiz")


#: Phrases that would tell the model the transcript is too long to use whole --
#: the judgement the discovery arm exists to measure. Kept separate from
#: LEAK_WORDS because this leak is about SCALE, not about the binding site.
SCALE_HINT_WORDS = ("too long", "will not finish", "reasonable time",
                    "computational budget", "nt of\nsequence in total",
                    "transcript lengths in this dataset", "budget",
                    "vectorise", "vectorize", "every position of every")


#: A HELM string with mixed chemistry, so a frame built from it exercises the
#: parsing the glossary describes.
_HELM = "RNA1{[cEt](G)[sp].d(A)[sp].[moe](T)[sp].d(C)[sp]}"


def _mol_col(n: int) -> dict:
    """Whichever single molecule column the current switch calls for.

    Built from `config.minimal_input_columns` rather than hardcoded, so a
    fixture cannot drift from the contract it is meant to be testing.
    """
    col = C.minimal_input_columns()[0]
    return {col: ([_HELM] * n if col == "x"
                  else ["ACGTACGTACGTACGTACGT"] * n)}


def _frame(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame({
        **_mol_col(n),
        "target_transcript": ["ACGT" * 300, "TTGA" * 900,
                              "GGCA" * 50, "CCTA" * 4000][:n],
    })


def _iso_frame(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        **_mol_col(n),
        "target_isoforms": [">NM_1\nACGTACGT\n>NM_2\nTTGATTGA"] * n,
    })


class TestNoLeakIntoThePrompt:
    def test_discovery_task_text_never_names_the_search(self):
        text = PROMPT_REGISTRY["feature_design_discovery"].lower()
        found = [w for w in LEAK_WORDS if w in text]
        # "bind " survives in the opening definition of an ASO, which is
        # deliberate and shared byte-for-byte with the located-site prompt.
        found = [w for w in found if w not in ("bind ", "binds")]
        assert not found, (
            f"the discovery prompt names {found}, which is the finding the "
            f"experiment exists to elicit; see the rule in prompts.py")

    def test_transcript_glossary_entry_states_only_what_the_column_holds(self):
        doc = COL_DOC["target_transcript"].lower()
        assert not [w for w in LEAK_WORDS if w in doc], (
            f"COL_DOC['target_transcript'] = {COL_DOC['target_transcript']!r} "
            f"tells the model what to do with the column, not what it holds")

    def test_generated_description_names_no_site(self):
        desc = dataset_description(_frame(), "ds", "transcript", ctx=50, slots=20)
        low = desc.lower()
        assert not [w for w in LEAK_WORDS if w in low], desc

    def test_the_scale_constraint_is_not_stated(self):
        """Noticing the transcript is too long to use whole IS the judgement."""
        text = PROMPT_REGISTRY["feature_design_discovery"].lower()
        found = [w for w in SCALE_HINT_WORDS if w in text]
        assert not found, (
            f"the discovery prompt hints at scale via {found}; that observation "
            f"is what the experiment measures, so stating it turns the test "
            f"into an instruction. The harness still enforces the budget via "
            f"config.FEATURE_SCRIPT_TIMEOUT -- it just does not announce it.")

    def test_the_description_does_not_state_scale_either(self):
        desc = dataset_description(_frame(), "ds", "transcript",
                                   ctx=50, slots=20).lower()
        assert not [w for w in SCALE_HINT_WORDS if w in desc], desc

    def test_the_downstream_ml_task_is_described(self):
        """The model must know its features train a held-out-scored regressor."""
        text = PROMPT_REGISTRY["feature_design_discovery"].lower()
        for phrase in ("machine learning model", "cross-validation",
                       "held-out", "training example"):
            assert phrase in text, f"missing {phrase!r}"

    def test_the_ml_description_names_no_model_family_or_metric(self):
        """Naming those would steer feature design for non-biological reasons."""
        text = PROMPT_REGISTRY["feature_design_discovery"].lower()
        for leak in ("random forest", "randomforest", "xgboost", "gradient",
                     "tree ensemble", "pearson", "spearman", "r2", "rmse"):
            assert leak not in text, f"prompt names {leak!r}"

    def test_located_prompt_is_untouched(self):
        """Every existing result must stay reproducible from this text."""
        assert feature_design_prompt(feature_notes=False) == (
            PROMPT_REGISTRY["feature_design"])
        assert FEATURE_DESIGN_PROMPT in PROMPT_REGISTRY["feature_design"]
        assert FEATURE_DESIGN_PROMPT not in PROMPT_REGISTRY[
            "feature_design_discovery"]

    def test_addenda_are_shared_between_the_two_task_texts(self):
        """Only the task text may differ, so within-run arms stay comparable."""
        for kw in ({}, {"literature": True}, {"vienna": False,
                                              "feature_notes": True}):
            a = feature_design_prompt(**kw)
            b = feature_design_prompt(discovery=True, **kw)
            tail_a = a.split("Requirements on your environment:", 1)[1]
            tail_b = b.split("Requirements on your environment:", 1)[1]
            assert tail_a == tail_b, kw


class TestTheModelSeesOnlyTwoColumns:
    def test_transcript_mode_withholds_every_site_column(self):
        cols = baseline_columns("transcript")
        assert "target_transcript" in cols
        for banned in ("site_pos", "site_len", "site_located", "binding_site_seq",
                       "site_revcomp", "mrna_context_window", "match_reason",
                       "orientation", "gene", "y"):
            assert banned not in cols

    def test_the_example_still_reveals_a_real_length(self):
        """Scale is not announced, but neither is it hidden.

        `example()` truncates a long value and says how long it was, so a model
        that reads its inputs learns the size without being told it matters.
        """
        desc = dataset_description(_frame(), "ds", "transcript", ctx=50, slots=20)
        assert "chars)" in desc

    def test_a_column_outside_the_allowlist_is_refused(self):
        df = _frame()
        df["site_pos"] = 10
        with pytest.raises(ValueError, match="site_pos"):
            dataset_description(df, "ds", "transcript", ctx=50, slots=20)


class TestTheThreeSettingsMoveTogether:
    @pytest.mark.parametrize("prompts,modes,row_set,arms,match", [
        (["feature_design_discovery"], ["window"], "full", ["aso-only"],
         "whole transcript"),
        (["feature_design"], ["transcript"], "located", ["aso-only"],
         "withhold every site column"),
        (["feature_design_discovery"], ["window"], "located", ["aso-only"],
         "whole transcript"),
        (["feature_design_discovery"], ["transcript"], "full", ["site-kmer"],
         "site-kmer"),
        (["feature_design_discovery"], ["transcript"], "full",
         ["site-onehot+vienna-all"], "site-onehot"),
    ])
    def test_mismatched_combinations_are_refused(self, prompts, modes, row_set,
                                                 arms, match):
        with pytest.raises(ValueError, match=re.escape(match)):
            check_discovery_config(prompts, modes, row_set, arms)

    def test_the_discovery_configuration_is_accepted(self):
        check_discovery_config(["feature_design_discovery"], ["transcript"],
                               "full", list(C.DISCOVERY_BASE_ARMS))

    def test_the_existing_configuration_is_accepted(self):
        check_discovery_config(list(C.PROMPTS_TO_RUN), list(C.LLM_INPUT_MODES),
                               C.LLM_ROW_SET, list(C.LLM_BASE_ARMS))

    def test_discovery_defaults_need_no_located_site(self):
        assert set(C.DISCOVERY_BASE_ARMS) <= C.SITE_FREE_ARMS

    def test_discovery_prompt_is_registered_and_usable(self):
        assert DISCOVERY_PROMPTS <= set(PROMPT_REGISTRY)


class TestOnlyTheAsoAndTargetReachTheModel:
    """The covariates are strong enough to carry a score on their own."""

    @pytest.mark.parametrize("mode,target", [("transcript", "target_transcript"),
                                             ("isoforms", "target_isoforms")])
    def test_exactly_one_molecule_column_and_one_target(self, mode, target):
        cols = baseline_columns(mode)
        assert len(cols) == 2 and cols[-1] == target
        # The HELM string already carries the bases, so they are never shipped
        # twice.
        assert cols[0] == ("x" if C.ASO_CHEMISTRY else "aso_sequence_5_to_3")
        assert not ({"x", "aso_sequence_5_to_3"} <= set(cols))

    @pytest.mark.parametrize("mode", ["transcript", "isoforms"])
    def test_chemistry_swaps_the_molecule_column(self, mode, monkeypatch):
        """Chemistry is a deliberate switch, not an accidental leak.

        `minimal` means "no assay covariate", not "bases only": sugar and
        linkage are properties of the molecule being designed. Turning
        ASO_CHEMISTRY on must add the HELM string and nothing else, because the
        baseline block starts encoding chemistry at the same moment and the two
        have to stay in step.
        """
        monkeypatch.setattr(C, "ASO_CHEMISTRY", False)
        off = baseline_columns(mode)
        monkeypatch.setattr(C, "ASO_CHEMISTRY", True)
        on = baseline_columns(mode)
        # Swapped, not added: one molecule column either way.
        assert len(on) == len(off) == 2
        assert set(on) - set(off) == {"x"}
        assert set(off) - set(on) == {"aso_sequence_5_to_3"}

    @pytest.mark.parametrize("mode", ["transcript", "isoforms"])
    def test_covariates_are_refused_even_if_the_allowlist_slips(self, mode,
                                                               monkeypatch):
        """The exclusion is asserted, not merely arranged."""
        monkeypatch.setattr(C, "minimal_input_columns",
                            lambda chemistry=None: ("aso_sequence_5_to_3",
                                                    "concentration"))
        with pytest.raises(ValueError, match="concentration"):
            baseline_columns(mode)

    @pytest.mark.parametrize("banned", ["concentration", "cell_line", "smiles",
                                        "gene", "targets", "y", "site_pos"])
    @pytest.mark.parametrize("mode", ["transcript", "isoforms"])
    def test_no_covariate_or_identifier_survives(self, mode, banned):
        assert banned not in baseline_columns(mode)


#: Genes these tests read out of the transcript cache. The cache is not
#: vendored -- it is fetched from NCBI -- so on a fresh clone there is nothing to
#: assert against, and a test that cannot see its input must say so rather than
#: fail as though the code were broken. Note what the skip also buys:
#: `test_curated_excludes_predictions` iterates the records it finds, so against
#: an empty cache it passed vacuously.
_CACHE_GENES = ("MAPT", "MALAT1", "SNHG14", "KRAS")
_MISSING = [g for g in _CACHE_GENES if not (C.TRANSCRIPTS / f"{g}.fna").exists()]

requires_transcripts = pytest.mark.skipif(
    bool(_MISSING),
    reason=f"transcript cache has no {', '.join(_MISSING)} "
           f"(in {C.TRANSCRIPTS}); run scripts/fetch_transcripts.py")


class TestIsoforms:
    @requires_transcripts
    def test_curated_policy_keeps_lncrnas(self):
        """MALAT1 and SNHG14 are NR_ only; an NM_-only filter would drop them."""
        for gene in ("MALAT1", "SNHG14"):
            assert load_isoforms(gene, "curated"), gene

    @requires_transcripts
    def test_curated_excludes_predictions(self):
        for r in load_isoforms("MAPT", "curated"):
            assert r["accession"].startswith(("NM_", "NR_")), r["accession"]

    @requires_transcripts
    def test_canonical_is_one_real_transcript_not_a_concatenation(self):
        """The bug this mode exists to avoid: 68 MAPT isoforms welded together."""
        iso = load_isoforms("MAPT", "canonical")
        assert len(iso) == 1
        # The concatenating reader returns 419,766 nt for MAPT; a real MAPT
        # transcript is a few kb. Anything near the former means the chimera
        # came back.
        assert len(iso[0]["seq"]) < 20_000, len(iso[0]["seq"])

    @requires_transcripts
    def test_all_is_a_superset_of_curated(self):
        a = {r["accession"] for r in load_isoforms("MAPT", "all")}
        c = {r["accession"] for r in load_isoforms("MAPT", "curated")}
        assert c < a

    def test_unknown_policy_is_refused(self):
        with pytest.raises(ValueError, match="unknown isoform policy"):
            load_isoforms("SOD1", "longest-ish")

    def test_missing_gene_is_empty_not_an_error(self):
        assert load_isoforms("NOT_A_GENE_12345") == []

    def test_fasta_keeps_accessions_attached(self):
        recs = [{"accession": "NM_1", "description": "", "seq": "ACGT"},
                {"accession": "NR_2", "description": "", "seq": "TTGA"}]
        assert isoform_fasta(recs) == ">NM_1\nACGT\n>NR_2\nTTGA"

    def test_fasta_carries_the_definition_line_when_enabled(self):
        recs = [{"accession": "NM_1", "description": "Homo sapiens X (X), "
                                                     "transcript variant a, mRNA",
                 "seq": "ACGT"}]
        assert "transcript variant a" in isoform_fasta(recs, descriptions=True)
        assert isoform_fasta(recs, descriptions=False) == ">NM_1\nACGT"

    @requires_transcripts
    def test_real_headers_carry_a_definition(self):
        """What the survey found: all 1,231 cached records have one."""
        recs = load_isoforms("KRAS", "curated")
        assert recs and all(r["description"] for r in recs)
        assert any("transcript variant" in r["description"] for r in recs)

    def test_gene_identity_leak_is_measured_not_assumed(self):
        """isoforms mode names the gene; the probe must report how much."""
        rng = np.random.default_rng(3)
        n = 240
        genes = np.array(["A", "B", "C"] * (n // 3))
        X = np.array([{"A": 0.0, "B": 5.0, "C": 10.0}[g] for g in genes])[:, None]
        X = X + rng.normal(0, .2, (n, 1))
        df = pd.DataFrame({"gene": genes, "site_located": np.arange(n) % 2 == 0,
                           "site_pos": rng.integers(0, 5000, n)})
        out = site_discovery.probe_site_awareness(X, ["f"], df)
        assert out["gene_auc"] > 0.95 and out["n_genes"] == 3

    def test_isoform_glossary_entry_leaks_nothing(self):
        doc = COL_DOC["target_isoforms"].lower()
        assert not [w for w in LEAK_WORDS if w in doc]
        for steer in ("which", "choose", "select", "relevant", "canonical"):
            assert steer not in doc, f"glossary steers via {steer!r}"

    def test_isoform_description_leaks_nothing(self):
        desc = dataset_description(_iso_frame(), "ds", "isoforms",
                                   ctx=50, slots=20).lower()
        assert not [w for w in LEAK_WORDS if w in desc], desc
        assert not [w for w in SCALE_HINT_WORDS if w in desc], desc

    def test_isoform_mode_is_a_discovery_mode(self):
        check_discovery_config(["feature_design_discovery"], ["isoforms"],
                               "full", list(C.DISCOVERY_BASE_ARMS))
        with pytest.raises(ValueError):
            check_discovery_config(["feature_design"], ["isoforms"], "located",
                                   ["aso-only"])

    def test_audit_flags_isoform_awareness_separately(self):
        code = ('def compute_features(df):\n'
                '    for f in df["target_isoforms"]:\n'
                '        recs = [r for r in f.split(">") if r.startswith("NM_")]\n'
                '    return 0, []\n')
        a = site_discovery.audit_script(code)
        assert a["uses_transcript"] and a["isoform_aware"]
        # Separate from the grade: choosing an isoform is not localising.
        assert a["grade"] == "reads_only"

    def test_a_plain_transcript_script_is_not_isoform_aware(self):
        code = ('def compute_features(df):\n'
                '    L = [len(t) for t in df["target_transcript"]]\n'
                '    return 0, []\n')
        assert not site_discovery.audit_script(code)["isoform_aware"]


class TestTheBareBaselineComparator:
    """`<arm>+LLM` with nothing to compare it against answers nothing."""

    def test_the_baselines_stage_cannot_reach_the_discovery_rows(self):
        """Why --with-baseline has to exist at all.

        If `ExperimentSpec` ever learns the discovery row set, this test fails
        and the flag should be reconsidered rather than left as a second way to
        do the same thing.
        """
        from oligobench.experiment import ExperimentSpec
        with pytest.raises(ValueError):
            ExperimentSpec(name="x", rows="full").validate()

    def test_run_accepts_the_flag(self):
        import inspect
        from oligobench.llm_design import _run
        p = inspect.signature(_run).parameters
        assert "with_baseline" in p
        # Off by default: this stage must not silently double as a baselines run.
        assert p["with_baseline"].default is False

    def test_baselines_only_is_its_own_flag_not_a_dry_run(self):
        """The comparator is reachable without paying for a generation.

        `dry_run` withholds the bare arms, matching upstream. Asking for the
        baseline alone therefore needs its own flag, and asking for both at
        once is a contradiction rather than a run that scores nothing.
        """
        import inspect
        from pathlib import Path
        from oligobench.llm_design import _run
        p = inspect.signature(_run).parameters
        assert p["baselines_only"].default is False
        # Refused on the arguments alone, before the row set is built, so the
        # check holds without a transcript cache.
        with pytest.raises(ValueError, match="pick one"):
            _run(Path("/nonexistent"), None, baselines_only=True, dry_run=True)


class TestTheChemistrySwitchMovesBothSides:
    """A baseline that encodes chemistry with a model that cannot see it would
    make the delta a statement about chemistry, not about feature design."""

    def test_the_context_manager_restores_the_global(self):
        from oligobench.llm_design import aso_chemistry
        before = C.ASO_CHEMISTRY
        with aso_chemistry(not before):
            assert C.ASO_CHEMISTRY is (not before)
        assert C.ASO_CHEMISTRY is before

    def test_it_restores_even_on_an_exception(self):
        from oligobench.llm_design import aso_chemistry
        before = C.ASO_CHEMISTRY
        with pytest.raises(RuntimeError):
            with aso_chemistry(not before):
                raise RuntimeError("boom")
        assert C.ASO_CHEMISTRY is before

    def test_none_is_a_no_op(self):
        from oligobench.llm_design import aso_chemistry
        before = C.ASO_CHEMISTRY
        with aso_chemistry(None):
            assert C.ASO_CHEMISTRY is before
        assert C.ASO_CHEMISTRY is before

    @pytest.mark.parametrize("chem,expect", [(False, "kmer_123_nomod"),
                                             (True,  "kmer_123_mod")])
    def test_the_baseline_block_tracks_the_switch(self, chem, expect,
                                                  monkeypatch):
        from oligobench.features import part2_aso_block
        monkeypatch.setattr(C, "ASO_CHEMISTRY", chem)
        monkeypatch.setattr(C, "ASO_ORDER", False)
        _, desc = part2_aso_block([_HELM] * 4)
        assert desc == expect

    def test_the_default_baseline_is_oligogyms_own_featuriser(self):
        """The reproduction is only worth anything if the comparator reuses it.

        `BASE_FEAT` is the featuriser OligoGym's sweep selects on both datasets.
        A baseline encoded any other way would be one the published work never
        ran, and the reproduction would establish nothing about it.
        """
        from oligobench.features import part2_aso_block
        assert C.ASO_CHEMISTRY is True and C.ASO_ORDER is False
        _, desc = part2_aso_block([_HELM] * 4)
        assert desc == C.BASE_FEAT == "kmer_123_mod"

    def test_baseline_and_model_agree_under_both_settings(self, monkeypatch):
        """Chemistry in the block implies HELM in the frame, and vice versa."""
        from oligobench.features import part2_aso_block
        helm = [_HELM] * 4
        for chem in (False, True):
            monkeypatch.setattr(C, "ASO_CHEMISTRY", chem)
            _, desc = part2_aso_block(helm)
            block_has_chem = desc.startswith("kmer_123_mod")
            frame_has_helm = "x" in baseline_columns("transcript")
            assert block_has_chem is frame_has_helm is chem

    def test_run_exposes_chemistry_and_defaults_to_the_config(self):
        import inspect
        from oligobench.llm_design import run
        p = inspect.signature(run).parameters
        assert "chemistry" in p and p["chemistry"].default is None


class TestTheSiRNAModality:
    """The siRNA arm reuses the ASO machinery; only molecule and text differ."""

    def test_the_aso_prompts_are_untouched(self):
        """Every ASO result already reported must stay reproducible."""
        assert len(PROMPT_REGISTRY["feature_design_discovery"]) == 3162
        assert "siRNA" not in PROMPT_REGISTRY["feature_design_discovery"]
        assert "duplex" not in PROMPT_REGISTRY["feature_design_discovery"]

    def test_the_shared_tail_is_literally_shared(self):
        """Composed from one slice, so the two cannot drift apart."""
        a = PROMPT_REGISTRY["feature_design_discovery"]
        b = PROMPT_REGISTRY["feature_design_discovery_sirna"]
        tail = "What the features are for"
        assert a[a.index(tail):] == b[b.index(tail):]

    def test_the_sirna_prompt_never_names_the_active_strand(self):
        """Which strand matters is the judgement, not a given."""
        text = PROMPT_REGISTRY["feature_design_discovery_sirna"].lower()
        for leak in ("guide strand", "passenger strand", "antisense strand",
                     "risc", "seed region", "complementar"):
            assert leak not in text, f"siRNA prompt names {leak!r}"
        assert not [w for w in LEAK_WORDS if w in text]

    def test_the_sirna_prompt_says_it_is_a_duplex(self):
        """The molecule class is described; only its internals are withheld."""
        text = PROMPT_REGISTRY["feature_design_discovery_sirna"].lower()
        assert "double-stranded" in text and "sirna" in text

    @pytest.mark.parametrize("modality,prompt", [
        ("aso", "feature_design_discovery"),
        ("sirna", "feature_design_discovery_sirna")])
    def test_matched_pairs_are_accepted(self, modality, prompt):
        check_discovery_config([prompt], ["transcript"], "full",
                               ["aso-only"], modality)

    @pytest.mark.parametrize("modality,prompt", [
        ("sirna", "feature_design_discovery"),
        ("aso", "feature_design_discovery_sirna")])
    def test_crossed_pairs_are_refused(self, modality, prompt):
        """A duplex under single-strand text, or the reverse, must not run."""
        with pytest.raises(ValueError, match="different modality"):
            check_discovery_config([prompt], ["transcript"], "full",
                                   ["aso-only"], modality)

    def test_the_glossary_follows_the_modality(self):
        """The molecule column is described as what the frame actually holds."""
        from oligobench.llm_design import MODALITY_COL_DOC
        sirna_doc = MODALITY_COL_DOC["sirna"]["x"].lower()
        assert "duplex" in sirna_doc and "rna2" in sirna_doc
        # ...and still says nothing about which strand to use.
        for leak in ("guide", "passenger", "risc", "which strand"):
            assert leak not in sirna_doc, f"glossary steers via {leak!r}"

    def test_unknown_modality_is_refused(self):
        with pytest.raises(ValueError, match="unknown modality"):
            check_discovery_config(["feature_design_discovery"], ["transcript"],
                                   "full", ["aso-only"], "shrna")

    # The tests above pin PROMPT_REGISTRY, which is the static snapshot. What a
    # run actually sends is composed separately, with the run's addenda, and for
    # a while the two disagreed: the composition path picked its task text from
    # a `discovery` boolean, which cannot express ASO vs siRNA, so every siRNA
    # run was sent the ASO text under the siRNA prompt's name. These pin the
    # composed text, which is the thing the model receives.

    @pytest.mark.parametrize("name,opening", [
        ("feature_design_discovery", "Antisense oligonucleotides"),
        ("feature_design_discovery_sirna", "Small interfering RNAs"),
    ])
    def test_the_composed_text_opens_with_its_own_molecule(self, name, opening):
        assert compose_prompt(name).startswith(opening)

    @pytest.mark.parametrize("notes", [True, False])
    @pytest.mark.parametrize("literature", [True, False])
    def test_the_composed_sirna_text_never_becomes_the_aso_text(self, notes,
                                                                literature):
        """The addenda must not be able to swap the task text back."""
        text = compose_prompt("feature_design_discovery_sirna", notes,
                              literature=literature)
        assert "Antisense oligonucleotides (ASOs) are short synthetic" not in text
        assert "double-stranded" in text

    def test_every_registered_prompt_composes_to_its_own_task_text(self):
        """No prompt may fall back to another's text, whatever is added."""
        for name in PROMPT_REGISTRY:
            composed = compose_prompt(name, feature_notes=False)
            assert composed == PROMPT_REGISTRY[name], name

    def test_an_unregistered_prompt_raises_rather_than_falling_back(self):
        with pytest.raises(ValueError, match="unknown prompt"):
            compose_prompt("feature_design_discovery_shrna")


class TestTheDiscoveryAudit:
    LOCALISER = (
        'def compute_features(df):\n'
        '    C = str.maketrans("ACGT", "TGCA")\n'
        '    for a, t in zip(df["aso_sequence_5_to_3"], df["target_transcript"]):\n'
        '        p = a.translate(C)[::-1]\n'
        '        hit = t.find(p)\n'
        '    return 0, []\n')
    TOLERANT = (
        'def compute_features(df):\n'
        '    def rc(s): return s.translate(str.maketrans("ACGT","TGCA"))[::-1]\n'
        '    def best(p, t, max_mismatch=2):\n'
        '        for i in range(len(t) - len(p)):\n'
        '            w = t[i:i+len(p)]\n'
        '        return 0\n'
        '    x = [best(rc(a), t) for a, t in zip(df.aso_sequence_5_to_3,\n'
        '                                        df.target_transcript)]\n'
        '    return 0, []\n')
    GC_ONLY = (
        'def compute_features(df):\n'
        '    g = [(s.count("G") + s.count("C")) / len(s)\n'
        '         for s in df["aso_sequence_5_to_3"]]\n'
        '    return 0, []\n')
    LENGTH_ONLY = (
        'def compute_features(df):\n'
        '    L = [len(t) for t in df["target_transcript"]]\n'
        '    return 0, []\n')

    @pytest.mark.parametrize("code,grade", [
        (LOCALISER, "exact_search"),
        (TOLERANT, "tolerant_search"),
        (GC_ONLY, "ignores_target"),
        (LENGTH_ONLY, "reads_only"),
    ])
    def test_grades(self, code, grade):
        assert site_discovery.audit_script(code)["grade"] == grade

    def test_gc_content_is_not_mistaken_for_a_search(self):
        """`.count("G")` is how nearly every script computes composition."""
        a = site_discovery.audit_script(self.GC_ONLY)
        assert not a["has_search"]

    def test_reversing_a_list_is_not_a_complement(self):
        code = ('def compute_features(df):\n'
                '    names = ["a", "b"][::-1]\n'
                '    x = [len(t) for t in df["target_transcript"]]\n'
                '    return 0, names\n')
        assert not site_discovery.audit_script(code)["has_complement"]

    def test_the_column_name_in_a_comment_is_not_a_use(self):
        code = ('def compute_features(df):\n'
                '    # ignores target_transcript entirely\n'
                '    return 0, []\n')
        assert not site_discovery.audit_script(code)["uses_transcript"]

    def test_unparseable_source_says_so_rather_than_guessing(self):
        a = site_discovery.audit_script("def compute_features(df:\n")
        assert a["grade"] == "not_parsed" and a["parse_error"]

    def test_evidence_carries_the_line_it_came_from(self):
        ev = site_discovery.audit_script(self.LOCALISER)["evidence"]
        assert ev and all("line" in e and e["source"] for e in ev)

    def test_probe_reports_the_absence_of_ground_truth(self):
        """Without the search, the site metrics are absent -- but SAID to be.

        They used to be indistinguishable from a probe that ran and found
        nothing, and gating the gene diagnostic on the search too meant a run
        without one lost the readout the limitations rest on.
        """
        r = site_discovery.probe_site_awareness(
            np.zeros((4, 2)), ["a", "b"], _frame())
        assert r["has_site_ground_truth"] is False
        assert "auc_located" not in r and "r_site_pos" not in r
        assert r["n_located"] is None and r["n_rows"] == 4

    def test_probe_returns_nothing_when_there_is_nothing_to_probe(self):
        assert site_discovery.probe_site_awareness(
            np.zeros((0, 0)), [], _frame()) == {}

    def test_probe_separates_located_rows_when_features_encode_the_site(self):
        rng = np.random.default_rng(0)
        n = 300
        located = np.arange(n) % 2 == 0
        # A feature that IS the answer: the probe must find it.
        X = np.where(located, 1.0, -1.0)[:, None] + rng.normal(0, .1, (n, 1))
        df = pd.DataFrame({"site_located": located,
                           "site_pos": rng.integers(0, 5000, n)})
        out = site_discovery.probe_site_awareness(X, ["f"], df)
        assert out["auc_located"] > 0.95

    def test_probe_reports_chance_when_features_know_nothing(self):
        rng = np.random.default_rng(1)
        n = 300
        located = np.arange(n) % 2 == 0
        X = rng.normal(0, 1, (n, 3))
        df = pd.DataFrame({"site_located": located,
                           "site_pos": rng.integers(0, 5000, n)})
        out = site_discovery.probe_site_awareness(X, list("abc"), df)
        assert 0.3 < out["auc_located"] < 0.7


class TestTheTimeout:
    def test_a_runaway_script_is_stopped(self):
        with pytest.raises(FeatureScriptTimeout):
            with _time_limit(1):
                while True:
                    pass

    def test_no_limit_means_no_interference(self):
        with _time_limit(None):
            assert sum(range(1000)) == 499500

    def test_the_alarm_is_cleared_afterwards(self):
        """A leaked alarm would fire during someone else's work."""
        import signal
        with _time_limit(30):
            pass
        assert signal.alarm(0) == 0
