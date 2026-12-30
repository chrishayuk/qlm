"""Run the named QLM-ARCH Rust fixtures. Empty filters and ignored tests fail."""
import json
import subprocess
import time

CASES = {
    "ARCH-01": [
        ("qlm_block", "fit::occurrence::tests::occurrence_v1_cannot_address_the_first_subject_from_the_final_question"),
        ("spell", "spelling_copy_uses_directed_occurrence_order_for_groups_and_age"),
        ("token_graph", "token_sequence::allocation_permutation_and_relationship_controls"),
        ("token_graph", "token_sequence::malformed_sequence_and_edge_exhaustion_are_refused"),
        ("qlm_block", "fit::native::tests::readout_features_match_every_frozen_reference_row_before_push"),
        ("qlm_block", "fit::native::tests::every_observation_matches_execution_including_end_reset_edit_and_replay"),
        ("cycle_review", "changing_only_the_source_changes_the_result_and_restores_exactly"),
        ("compose_sections", "slot_edit::a_relation_move_and_its_inverse_control_the_composed_read"),
        ("compose_numeric", "identity::re_pointing_a_mentions_identity_changes_its_operand"),
    ],
    "ARCH-02": [
        ("compose_sections", "slot_identity_sets::identity_controls_word_prediction_without_a_numeric_stage"),
        ("compose_sections", "slot_identity_sets::a_repoint_resolves_the_read_and_its_trace_names_the_identity_edge"),
        ("qlm_block", "cycle::identity::tests::pending_focus_blocks_both_an_older_namesake_and_a_sole_label_until_binding"),
        ("qlm_block", "copy_read::identity_tests::successor_admission_and_form_evidence_vary_independently"),
        ("qlm_block", "occurrence::reuse::tests::a_masked_form_can_supply_run_evidence_without_receiving_mass"),
        ("qlm_block", "occurrence::reuse::tests::masked_evidence_can_move_the_split_at_fixed_reuse_mass"),
        ("qlm_block", "slots::versions::tests::bindings::bound_slot_paths_follow_identity_before_word_projection"),
        ("qlm_block", "slots::versions::tests::chain::identities_versions_and_current_inverse_are_independent_of_labels"),
    ],
    "ARCH-03": [
        ("deferred_session", "rare_witness_survives_live_pushes_edit_and_replay"),
        ("compose_numeric", "a_later_read_computes_once_from_every_result_its_operand_may_be"),
    ],
    "ARCH-04": [
        ("architecture", "one_execution_survives_either_goals_release"),
        ("qlm_block", "cycle::selection::tests::another_holder_keeps_the_offer_and_stale_expiry_is_idempotent"),
    ],
    "ARCH-05": [
        ("qlm_block", "quantity::holders::tests::a_revision_pin_is_evidence_for_its_operand_and_cannot_replace_it"),
        ("qlm_block", "cycle::identity::tests::revisions_are_readable_only_under_their_own_mentions"),
        ("compose_numeric", "graph_edit::a_mention_edit_makes_held_results_computed_from_it_ineligible_history"),
        ("compose_numeric", "graph_edit::successive_mention_edits_keep_each_version_and_each_result_reads_its_own"),
    ],
    "ARCH-06": [
        ("compose_numeric", "identity::mentions_that_do_not_fit_refuse_the_read_never_fall_back_to_text"),
        ("compose_numeric", "identity::a_saying_with_no_supported_explanation_refuses_the_read_never_uniform_weights"),
        ("qlm_block", "cycle::identity::tests::unexamined_pending_and_identified_never_share_an_encoding"),
        ("graph_writes", "a_refused_list_names_its_cause_and_writes_nothing"),
    ],
    "ARCH-07": [
        ("architecture", "a_pruned_survivor_is_not_committed"),
        ("cycle_review", "proposing_is_charged_and_stops_the_cycle_when_spent"),
        ("cycle_review", "a_full_graph_stops_the_cycle_explicitly"),
        ("cycle", "a_refused_step_leaves_the_graph_unchanged"),
    ],
    "ARCH-08": [
        ("architecture", "unseen_program_is_addressed_by_content_and_executed"),
        ("saved_capabilities", "a_reopened_session_executes_the_acquired_capability"),
        ("saved_capabilities", "the_numeric_read_refuses_ids_it_cannot_resolve"),
    ],
    "ARCH-09": [
        ("exact_memory_read", "graph_readout_loss_agrees_with_the_live_base_across_sentence_boundaries"),
        ("saved", "forms::an_exact_memory_comes_back_and_follows_its_weight"),
        ("exact_mix", "the_operator_reads_its_context_from_the_token_nodes"),
        ("qlm_block", "fit::embed::tests::the_embedding_is_u_root_s_and_deterministic"),
        ("qlm_block", "fit::relevance::tests::running_sums_form_the_reference_system"),
    ],
}


def main():
    cmd = ["cargo", "test", "--locked", "-p", "qlm-block", "--no-run",
           "--message-format=json-render-diagnostics", "--lib"]
    for target in sorted({target for group in CASES.values() for target, _ in group} - {"qlm_block"}):
        cmd += ["--test", target]
    paths = {}
    for line in subprocess.check_output(cmd, text=True).splitlines():
        artifact = json.loads(line)
        if artifact.get("executable") and artifact["profile"]["test"]:
            paths[artifact["target"]["name"]] = artifact["executable"]
    start = time.monotonic()
    for group, tests in CASES.items():
        if not tests:
            raise SystemExit(f"{group} has no tests")
        for target, name in tests:
            print(group, target, name, flush=True)
            run = subprocess.run([paths[target], "--exact", name, "--color", "never"],
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            if run.returncode or f"test {name} ... ok" not in run.stdout.splitlines():
                raise SystemExit(f"Failed, missing or ignored fixture\n{run.stdout}")
    print(f"QLM-ARCH fixtures passed in {time.monotonic() - start:.2f}s after compilation")


if __name__ == "__main__":
    main()
