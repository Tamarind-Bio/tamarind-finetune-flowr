# Vendored from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8, docked_pdb.py (unchanged).
#!/usr/bin/env python3
"""Build a receptor-ligand PDB without re-perceiving either structure."""

import argparse
import os
import sys


ATOM_RECORDS = ("ATOM  ", "HETATM")


def _pdb_serial(text):
    """Parse a fixed-width PDB serial, matching awk's historical `+ 0` behavior."""
    try:
        return int(text)
    except ValueError:
        return 0


def _has_atoms(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path) as fh:
        return any(line.startswith(ATOM_RECORDS) for line in fh)


# Lowercase is included because the PDB chainID column is one character and case-SENSITIVE, so
# large assemblies legitimately use a..z. Stopping at 36 meant a receptor occupying every
# uppercase and digit id fell through to the no-free-id path below while 26 valid ids remained.
CHAIN_ID_CANDIDATES = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                       "abcdefghijklmnopqrstuvwxyz"
                       "0123456789")


def _receptor_chain_ids(receptor_lines):
    return {line[21] for line in receptor_lines
            if line.startswith(ATOM_RECORDS) and len(line) > 21}


def _free_chain_id(used):
    for candidate in CHAIN_ID_CANDIDATES:
        if candidate not in used:
            return candidate
    return None


def _ligand_atom_line(line, serial, normalize_ligand, chain_id=None):
    if normalize_ligand:
        line = "HETATM" + line[6:17] + "LIG" + line[20:]
    if chain_id is not None and len(line) > 21:
        line = line[:21] + chain_id + line[22:]
    merged = f"{line[:6]}{serial:5d}{line[11:]}"
    return merged if merged.endswith("\n") else merged + "\n"


def merge_receptor_and_ligand_pdb(
    receptor_path,
    ligand_path,
    out_path,
    *,
    normalize_ligand=False,
    rechain_ligand=False,
):
    """Merge one receptor and one ligand while preserving coordinates and connectivity.

    Returns False without creating ``out_path`` unless both inputs contain at least one
    ATOM/HETATM record. Ligand serials and CONECT references are offset beyond the largest
    receptor serial. When ``normalize_ligand`` is true, every ligand atom is written as
    HETATM/LIG so a small molecule cannot be mistaken for a polymer residue.

    ``rechain_ligand`` is the POLYMER counterpart. A small-molecule ligand is disambiguated by
    ``normalize_ligand`` alone (HETATM plus resname LIG), but a docked PEPTIDE is a polymer with
    its own chain and residue numbering, and docking tools conventionally emit it as chain A
    residues 1..N, which is exactly what the receptor usually already occupies. PDB residue
    identity is (chain, resSeq, iCode), so without this the merged file carries two different
    residues with identical identity and a parser silently keeps one. Moving the ligand to an
    unused chain resolves it without renumbering anything.
    """
    if not _has_atoms(receptor_path) or not _has_atoms(ligand_path):
        return False

    offset = 0
    receptor_lines = []
    with open(receptor_path) as receptor:
        for line in receptor:
            if line.startswith(("ATOM  ", "HETATM", "TER")):
                offset = max(offset, _pdb_serial(line[6:11]))
            if line.split()[:1] != ["END"]:
                receptor_lines.append(line if line.endswith("\n") else line + "\n")

    ligand_chain = None
    if rechain_ligand:
        ligand_chain = _free_chain_id(_receptor_chain_ids(receptor_lines))
        if ligand_chain is None:
            # REFUSE rather than fall through. Writing the ligand on its own chain here is not a
            # degraded merge, it is precisely the (chain, resSeq, iCode) collision rechain_ligand
            # exists to prevent: a docked peptide arrives as chain A residues 1..N, which the
            # receptor usually already occupies, and a parser then silently keeps one of each
            # colliding pair. Emitting that quietly is worse than emitting nothing, because the
            # file looks complete. Both call sites branch on this boolean.
            print(f"docked-complex merge refused: receptor already uses all "
                  f"{len(CHAIN_ID_CANDIDATES)} chain ids, so the ligand cannot be given a free "
                  f"one and would collide with receptor residues", file=sys.stderr)
            return False

    tmp_path = f"{out_path}.tmp"
    try:
        with open(tmp_path, "w") as merged:
            merged.writelines(receptor_lines)
            with open(ligand_path) as ligand:
                for line in ligand:
                    if line.startswith(ATOM_RECORDS):
                        serial = _pdb_serial(line[6:11]) + offset
                        merged.write(
                            _ligand_atom_line(line, serial, normalize_ligand, ligand_chain))
                    elif line.startswith("CONECT"):
                        body = line[6:].rstrip()
                        targets = [body[i:i + 5].strip() for i in range(0, len(body), 5)]
                        merged.write(
                            "CONECT"
                            + "".join(
                                f"{_pdb_serial(target) + offset:5d}"
                                for target in targets
                                if target
                            )
                            + "\n"
                        )
            merged.write("END\n")
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receptor")
    parser.add_argument("ligand")
    parser.add_argument("output")
    parser.add_argument(
        "--normalize-ligand",
        action="store_true",
        help="write ligand atoms as HETATM records with residue name LIG",
    )
    parser.add_argument(
        "--rechain-ligand",
        action="store_true",
        help="move ligand atoms to a chain id the receptor does not use (for polymer ligands)",
    )
    args = parser.parse_args(argv)

    try:
        merged = merge_receptor_and_ligand_pdb(
            args.receptor,
            args.ligand,
            args.output,
            normalize_ligand=args.normalize_ligand,
            rechain_ligand=args.rechain_ligand,
        )
    except OSError as exc:
        print(f"docked-complex merge failed: {exc}", file=sys.stderr)
        return 1
    if not merged:
        print(
            "docked-complex merge skipped: receptor or ligand contains no atoms",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
