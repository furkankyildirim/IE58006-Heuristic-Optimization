"""B2: the 170 moves, the four-edge Delta and the reversal."""

import pytest

# Part A1: in s, city 10 is at position 12 and city 2 at position 14
A1_MOVE = (12, 14)


def test_there_are_170_moves_in_lexicographic_order(nb):
    assert len(nb) == 170 == 20 * 17 // 2
    assert nb.moves == sorted(nb.moves)
    assert (0, 19) not in nb.moves and (4, 5) not in nb.moves
    assert (0, 18) in nb.moves and (1, 19) in nb.moves


def test_delta_of_the_part_a1_move(nb, s_a1):
    assert nb.delta(s_a1, A1_MOVE) == pytest.approx(0.16)


def test_edges_of_the_part_a1_move(nb, s_a1):
    removed, inserted = nb.edges(s_a1, A1_MOVE)

    assert removed == ((10, 3), (2, 9))
    assert inserted == ((10, 2), (3, 9))


@pytest.mark.parametrize("tour_name", ["baseline_tour", "s_a1"])
def test_four_edge_delta_equals_a_full_re_evaluation_for_every_move(request, instance, nb, tour_name):
    tour = request.getfixturevalue(tour_name)
    before = instance.tour_length(tour)

    for move in nb.moves:
        after = instance.tour_length(nb.apply(tour, move))
        assert nb.delta(tour, move) == pytest.approx(after - before, abs=1e-9), move


def test_apply_keeps_a_permutation_fixes_position_0_and_leaves_its_input_alone(nb, baseline_tour):
    before = list(baseline_tour)

    for move in nb.moves:
        new = nb.apply(baseline_tour, move)
        assert sorted(new) == list(range(20))
        assert new[0] == baseline_tour[0]

    assert baseline_tour == before


def test_every_move_changes_the_tour(nb, baseline_tour):
    from ts_tsp import canonical

    assert all(canonical(nb.apply(baseline_tour, m)) != canonical(baseline_tour) for m in nb.moves)
