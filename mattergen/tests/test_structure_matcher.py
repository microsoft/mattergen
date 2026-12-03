from typing import List, Tuple

import pytest
from pymatgen.core import Element, Structure

from mattergen.evaluation.utils.structure_matcher import (
    DefaultDisorderedStructureMatcher,
    DefaultOrderedStructureMatcher,
    check_is_disordered,
)


@pytest.fixture
def test_structures_for_matcher() -> List[Structure]:
    lattice = [[6, 0, 0], [0, 6, 0], [0, 0, 6]]
    coords = [[0, 0, 0], [0.5, 0.5, 0.5], [0.4, 0.6, 0.2], [0, 0, 0.75]]
    structures = [
        Structure(
            lattice=lattice,
            species=["O2-", "O2-", "Be2+", "Po2+"],
            coords=coords,
        ),
        Structure(
            lattice=lattice,
            species=["O2-", "O2-", "Sr2+", "Ba2+"],
            coords=coords,
        ),
        Structure(
            lattice=lattice,
            species=["Zn", "Zn", "Cl", "Cl"],
            coords=coords,
        ),
        Structure(
            lattice=lattice,
            species=["Fe", "Fe", "Ni", "Mn"],
            coords=coords,
        ),
        Structure(
            lattice=lattice,
            species=["Ni", "Fe", "Mn", "Fe"],
            coords=coords,
        ),
        Structure(
            lattice=lattice,
            species=["Fe", "Ni", "Ni", "Mn"],
            coords=coords,
        ),
        Structure(
            lattice=lattice,
            species=["O2-", "O2-", "Ba2+", "Sr2+"],
            coords=coords,
        ),
        Structure(
            lattice=lattice,
            species=["O2-", "O2-", "Ba2+", "Sr2+"],
            coords=[[0, 0, 0], [0.75, 0.2, 0.1], [0.25, 0.3, 0.5], [0, 0, 0.75]],
        ),
        Structure(
            lattice=lattice,
            species=["Fe", "Fe", "Ni", "Mn"],
            coords=[[0, 0, 0], [0.3, 0.2, 0.1], [0.23, 0.3, 0.3], [0, 0, 0.3]],
        ),
        Structure(
            lattice=lattice,
            species=["O2-", "O2-", "Ba2+", "Sr2+"],
            coords=coords,
        ).replace_species({"Ba2+": "Ba0.5Sr0.5", "Sr2+": "Ba0.5Sr0.5"}),
        Structure(
            lattice=lattice,
            species=["O2-", "O2-", "Ba2+", "Sr2+"],
            coords=coords,
        ).replace_species({"Ba2+": "Ba0.1Sr0.9", "Sr2+": "Ba0.1Sr0.9"}),
        Structure(
            lattice=lattice,
            species=["Fe", "Fe", "Ni", "Mn"],
            coords=coords,
        ).replace_species(
            {"Fe": "Fe0.5Ni0.25Mn0.25", "Ni": "Fe0.5Ni0.25Mn0.25", "Mn": "Fe0.5Ni0.25Mn0.25"}
        ),
    ]

    return structures


@pytest.mark.parametrize(
    "index, expected_is_disordered, expected_substitutional_groups",
    [
        (0, False, [[]]),
        (1, True, [[Element("Ba"), Element("Sr")]]),
        (2, False, [[]]),
        (3, True, [[Element("Mn"), Element("Fe"), Element("Ni")]]),
    ],
)
def test_disordered_checker(
    test_structures_for_matcher,
    index: int,
    expected_is_disordered: bool,
    expected_substitutional_groups: list[list[Element]],
):
    structures = test_structures_for_matcher

    is_disordered, substitutional_groups = check_is_disordered(
        structure=structures[index],
        relative_radius_difference_threshold=0.3,
        electronegativity_difference_threshold=1.0,
    )
    assert is_disordered == expected_is_disordered
    assert substitutional_groups == expected_substitutional_groups


@pytest.mark.parametrize(
    "indices, expected_match",
    [
        ([0, 0], True),  # Identical structures
        ([0, 1], False),  # Different cations
        ([3, 4], True),  # Metal alloys same formula
        ([3, 5], False),  # Metal alloys different formula, strict formula enforcement
        ([1, 6], True),  # Ionic same cations different positions but equivalent
        ([1, 7], False),  # Ionic, Same species different positions
        ([3, 8], False),  # Metal, Same species different positions
        ([1, 9], True),  # Ionic, same system but one is disordered
        ([1, 10], False),  # Ionic, different stechiometry and one is disordered
        ([9, 10], False),  # Ionic, different stechiometry and both are disordered
        ([3, 11], True),  # Metallic, ordered vs disordered
        ([4, 11], True),  # Ionic, ordered vs disordered
    ],
)
def test_structure_comparison(
    test_structures_for_matcher,
    indices: Tuple[int, int],
    expected_match: bool,
):
    structures = test_structures_for_matcher
    id_1, id_2 = indices
    disordered_structure_matcher = DefaultDisorderedStructureMatcher()
    assert disordered_structure_matcher.fit(structures[id_1], structures[id_2]) == expected_match


def test_structure_matcher_ignores_formal_space_group():
    structure_1 = Structure(
        lattice=[[6, 0, 0], [0, 6, 0], [0, 0, 6]],
        species=["Cr4+", "F-", "F-", "F-", "F-"],
        coords=[[0, 0, 0], [0.5, 0.3, 0.3], [0.5, 0.3, 0.7], [0.5, 0.7, 0.3], [0.5, 0.7, 0.7]],
    )
    structure_2 = Structure(
        lattice=[[6, 0, 0], [0, 6, 0], [0, 0, 6]],
        species=["Cr4+", "F-", "F-", "F-", "F-"],
        coords=[[0, 0, 0], [0.5, 0.2, 0.3], [0.5, 0.2, 0.7], [0.5, 0.8, 0.3], [0.5, 0.8, 0.7]],
    )

    # The two structures are almost identical, but they have different space groups
    assert structure_1.get_space_group_info(symprec=0.1) != structure_2.get_space_group_info(
        symprec=0.1
    )

    assert DefaultOrderedStructureMatcher().fit(structure_1, structure_2)
    assert DefaultDisorderedStructureMatcher().fit(structure_1, structure_2)


@pytest.mark.parametrize(
    "species, coords, expected_valid",
    [
        (["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], True),  # 1:1 ionic
        (
            ["Al", "Al", "O", "O", "O"],
            [[0, 0, 0], [0.2, 0.2, 0.2], [0.4, 0.4, 0.4], [0.6, 0.6, 0.6], [0.8, 0.8, 0.8]],
            True,
        ),  # non-1:1 ionic
        (
            ["Na", "F", "F"],
            [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
            False,
        ),  # charge unbalanced
        (["He", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]], False),  # noble gas + non-metal
        (["He", "Ne"], [[0, 0, 0], [0.5, 0.5, 0.5]], False),  # two oxidation_states=None elements
        (
            ["Na", "Cl", "At"],
            [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
            False,
        ),  # neutral pair + oxidation_states=None element
        (
            ["At", "Fr"],
            [[0, 0, 0], [0.5, 0.5, 0.5]],
            False,
        ),  # non-alloy oxidation_states=None pair (fails ox-state guard)
        (
            ["O", "F", "F"],
            [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
            False,
        ),  # ICSD24 (>5) sentinel: O has only negative states [-2, -1], so no neutral OF2
        (["He"], [[0, 0, 0]], True),  # single-element fast path
        (["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]], True),  # metal alloy
        (
            ["Fe", "Ra"],
            [[0, 0, 0], [0.5, 0.5, 0.5]],
            True,
        ),  # metal alloy with oxidation_states=None metal
    ],
)
def test_is_smact_valid(
    species: list[str], coords: list[list[float]], expected_valid: bool
) -> None:
    from mattergen.evaluation.metrics.structure import is_smact_valid

    structure = Structure(
        lattice=[[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        species=species,
        coords=coords,
    )
    assert is_smact_valid(structure) is expected_valid


def test_smact_validity_option_flags() -> None:
    from mattergen.evaluation.metrics.structure import smact_validity

    # Charge-balanced pair whose neutral states violate Pauling electronegativity under ICSD24 (>5)
    assert (
        smact_validity(("S", "Kr"), (1, 1), use_pauling_test=True, use_element_symbol=True)
        is False
    )
    assert (
        smact_validity(("S", "Kr"), (1, 1), use_pauling_test=False, use_element_symbol=True)
        is True
    )
    # oxidation_states=None elements return False even with use_pauling_test=False
    assert (
        smact_validity(("He", "Ne"), (1, 1), use_pauling_test=False, use_element_symbol=True)
        is False
    )
    assert (
        smact_validity(("Fe", "Ra"), (1, 1), include_alloys=False, use_element_symbol=True)
        is False
    )
    assert (
        smact_validity(("Fe", "Ra"), (1, 1), include_alloys=True, use_element_symbol=True)
        is True
    )


def test_lmdb_reference_dataset_roundtrip(tmp_path) -> None:
    from pymatgen.entries.computed_entries import ComputedStructureEntry

    from mattergen.evaluation.reference.reference_dataset import ReferenceDataset
    from mattergen.evaluation.reference.reference_dataset_serializer import LMDBGZSerializer

    structure = Structure(
        lattice=[[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        species=["Na", "Cl"],
        coords=[[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    ref = ReferenceDataset.from_entries(
        name="test",
        entries=[ComputedStructureEntry(structure=structure, energy=-5.0)],
    )
    archive_path = str(tmp_path / "ref.gz")
    LMDBGZSerializer().serialize(ref, archive_path)
    loaded = LMDBGZSerializer().deserialize(archive_path)
    assert loaded.name == "test"
    assert len(loaded) == 1
