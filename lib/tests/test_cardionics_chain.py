"""Tests for the Cardionics Holter chain parser (.chn + ISHNE chunks)."""

from __future__ import annotations

import binascii
import dataclasses
import struct
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from ecgdatakit.exceptions import CorruptedFileError
from ecgdatakit.parsing.parser import FileParser
from ecgdatakit.parsing.parsers import ishne_holter
from ecgdatakit.parsing.parsers.cardionics_chain import CardionicsChainParser
from tests.conftest import create_ishne_binary

RATE = 10
START = datetime(2009, 9, 17, 8, 21, 6)
PREFIX = "090917082106ABC-DE"

# End record of a recorder chain, as written: name "End", then bytes that are not data
END_RECORD = bytes.fromhex(
    "840300009f07000011000900d9070800350031001c03456e6400f4773a8af477"
    "f1abe5772000000010000000000000000000000000000000f03f1d0000001400"
    "d4e1120060e01a0074f91200f088f977781cf477ffffffff3a8af4778e05cd7c"
    "0000140000000000100000003f170e7740e0dc7c1000000010000000a9160e77"
    "100000000f0000000100000000000000186b0e776ae4120001000000016b0e77"
    "6ae412000100000020ea1200000000000000008038ea12000000008000000000"
    "00000000090000002d0039003000300030003000300030003000300030003000"
    "300030003000300030003000ace41200c01ddb020010000000000000b4bff477"
    "bdabe57754020000000000000000000000000000"
)

# End record of a second recorder chain, 13 s after the start of its last chunk
END_RECORD_2 = bytes.fromhex(
    "84030000a91800000b000a00db070e0039003200a903456e640059000d000000"
    "fe01000039863a7e00000000c07459000b00000000020000dce312004d656173"
    "757265732e2e2e0020e412000821240000000000f76a927c94e41200fe6a927c"
    "f8fbfd7f08212400000000001400000001000000cce412000000000000000000"
    "18e51200ca9e73010000000000000000000000000000000018000a0200fcfd7f"
    "00000000780114000000000068e4120028c23a7e8201070008000000e2020a00"
    "0000000001000000b0e41200d5c13a7e8201070008000000e2020a00e9c13a7e"
    "18e51200ca9e73010000000000000000ca9e73010000000080e412005ce51200"
    "f270ef779d70ef77550001011000000010000000"
)


def chain_record(nominal: int, elapsed: int, written: tuple, name: str) -> bytes:
    """One 276-byte record: lengths, write time (day first) and chunk name."""
    data = struct.pack("<II7H", nominal, elapsed, *written) + name.encode("latin-1")
    return data + bytes(276 - len(data))


def recorder_chain(prefix: str = PREFIX) -> bytes:
    """The chain of a 1951 s recording: chunks starting at 900 s and 1800 s, then End."""
    return (chain_record(900, 900, (17, 9, 2009, 8, 36, 18, 515), f"{prefix}_1.ecg")
            + chain_record(900, 1800, (17, 9, 2009, 8, 51, 18, 453), f"{prefix}_2.ecg")
            + END_RECORD)


def ishne_chunk(first: int, samples: int, start: datetime, rate: int = RATE,
                patient_id: bytes = b"P0001") -> bytes:
    """ISHNE file of two leads: lead I counts on from *first*, lead II is its negative."""
    head = bytearray(create_ishne_binary(nleads=2, sr=rate, samples_per_lead=1)[:522])
    struct.pack_into("<i", head, 14, samples)
    struct.pack_into("<hhh", head, 138, start.day, start.month, start.year)
    struct.pack_into("<hhh", head, 150, start.hour, start.minute, start.second)
    head[108:128] = patient_id.ljust(20, b"\x00")
    struct.pack_into("<H", head, 8, binascii.crc_hqx(bytes(head[10:522]), 0xFFFF))
    ramp = (first + np.arange(samples)) % 30000
    frames = np.column_stack([ramp, -ramp]).astype("<i2")
    return bytes(head) + frames.tobytes()


def chunk_names(count: int, prefix: str = PREFIX) -> list[str]:
    """The first chunk has the name of the chain, the next ones a number."""
    return [f"{prefix}.ecg"] + [f"{prefix}_{i}.ecg" for i in range(1, count)]


def write_recording(folder: Path, seconds=(900, 900, 151), names=None,
                    chain: bytes | None = None, chunk_starts: bool = False,
                    prefix: str = PREFIX) -> Path:
    """Chunk files of consecutive seconds and their chain.

    Each chunk header holds the start of the recording, as the recorder
    writes it, or the start of the chunk with *chunk_starts*.
    """
    names = names or chunk_names(len(seconds), prefix)
    folder.mkdir(parents=True, exist_ok=True)
    first = 0
    for name, length in zip(names, seconds):
        samples = round(length * RATE)
        start = START + timedelta(seconds=first / RATE) if chunk_starts else START
        (folder / name).write_bytes(ishne_chunk(first, samples, start))
        first += samples
    path = folder / f"{prefix}.chn"
    path.write_bytes(recorder_chain() if chain is None else chain)
    return path


def parse(path: Path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        record = CardionicsChainParser().parse(path)
    return record, [str(w.message) for w in caught]


def expected_ramp(seconds: float) -> np.ndarray:
    return (np.arange(round(seconds * RATE)) % 30000).astype(np.float64)


# Start of a chunk file found on a damaged disk: the log of another program, in UTF-16
LOG = ("op\\TEMP\\UPDATE\\idx\\master.idx'.\r\n[UPDLIB] [ERROR] Gestionnaire de "
       "t\u00e9l\u00e9chargements : une erreur s'est produite.\r\n").encode("utf-16-le")
BAD_MAGIC = "Bad ISHNE magic number: b'o\\x00p\\x00\\\\\\x00T\\x00', expected b'ISHNE1.0'"


def overwrite_start(path: Path, size: int = 4096) -> None:
    """Replace the first *size* bytes of a chunk file with the log, the file keeps its size."""
    data = bytearray(path.read_bytes())
    assert len(data) > size
    data[:size] = (LOG * (size // len(LOG) + 1))[:size]
    path.write_bytes(bytes(data))


def remove_start_time(path: Path) -> None:
    """Set the record date of a chunk header to zeros, which is not a date."""
    data = bytearray(path.read_bytes())
    struct.pack_into("<hhh", data, 138, 0, 0, 0)
    struct.pack_into("<H", data, 8, binascii.crc_hqx(bytes(data[10:522]), 0xFFFF))
    path.write_bytes(bytes(data))


def gap_warning(name: str, seconds: int, error: str = BAD_MAGIC) -> str:
    return (f"Cardionics chain: chunk {name} of {PREFIX}.chn cannot be read, "
            f"its {seconds} s are filled with NaN: {error}")


def start_warning(source: str, start: datetime = START) -> str:
    return (f"Cardionics chain: the first chunk of {PREFIX}.chn cannot be read, the start "
            f"of the recording ({start:%Y-%m-%d %H:%M:%S}) is taken from chunk {source}")


START_UNKNOWN = (f"Cardionics chain: the first chunk of {PREFIX}.chn cannot be read and "
                 "the other chunks do not tell the start of the recording, it is not known")


def assert_gaps(record, gaps: list[tuple[int, int]], seconds: float) -> None:
    """Both leads hold the ramp, with NaN from *start* to *stop* of each gap."""
    ramp = expected_ramp(seconds)
    for start, stop in gaps:
        ramp[start:stop] = np.nan
    np.testing.assert_array_equal(record.leads[0].samples, ramp)
    np.testing.assert_array_equal(record.leads[1].samples, -ramp)
    assert record.recording.duration == timedelta(seconds=len(ramp) / RATE)


class TestRecorderChain:
    def test_record_bytes_match_the_recorder_layout(self):
        data = recorder_chain()
        assert len(data) == 3 * 276
        assert data[22:46] == f"{PREFIX}_1.ecg".encode()
        assert struct.unpack_from("<II", END_RECORD) == (900, 1951)

    def test_chunks_joined_in_chain_order(self, tmp_path: Path):
        record, other = parse(write_recording(tmp_path))
        assert other == []
        assert [lead.label for lead in record.leads] == ["I", "II"]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))
        np.testing.assert_array_equal(record.leads[1].samples, -expected_ramp(1951))

    def test_times_and_duration(self, tmp_path: Path):
        record, _ = parse(write_recording(tmp_path))
        assert record.recording.date == START
        assert record.recording.duration == timedelta(seconds=1951)
        assert record.leads[0].sampling_rate == RATE

    def test_chunk_metadata(self, tmp_path: Path):
        path = write_recording(tmp_path)
        record, _ = parse(path)
        raw = record.raw_metadata
        assert raw["filepath"] == str(path)
        assert raw["end_record"] is True
        assert raw["end_elapsed_s"] == 1951
        assert raw["end_written_at"] == datetime(2009, 9, 17, 8, 53, 49, 796000)
        chunks = raw["chunks"]
        assert [c["name"] for c in chunks] == chunk_names(3)
        assert [c["listed"] for c in chunks] == [False, True, True]
        assert [c["first_sample"] for c in chunks] == [0, 9000, 18000]
        assert [c["samples"] for c in chunks] == [9000, 9000, 1510]
        assert [c["start_s"] for c in chunks] == [0, 900, 1800]
        assert [c["end_s"] for c in chunks] == [900, 1800, 1951]
        assert [c["nominal_s"] for c in chunks] == [None, 900, 900]
        assert [c["start"] for c in chunks] == [START] * 3
        assert [c["error"] for c in chunks] == [None] * 3
        assert raw["start_inferred_from"] is None
        assert raw["pauses"] == []
        assert [c["written_at"] for c in chunks] == [
            None,
            datetime(2009, 9, 17, 8, 36, 18, 515000),
            datetime(2009, 9, 17, 8, 51, 18, 453000),
        ]
        assert chunks[0]["ishne"]["checksum_valid"] is True

    def test_ecg_files(self, tmp_path: Path):
        record, _ = parse(write_recording(tmp_path))
        assert [f.error for f in record.ecg_files] == [""] * 3
        assert [(f.name, f.start, f.end, f.samples) for f in record.ecg_files] == [
            (f"{PREFIX}.ecg", START, START + timedelta(seconds=900), 9000),
            (f"{PREFIX}_1.ecg", START + timedelta(seconds=900), START + timedelta(seconds=1800), 9000),
            (f"{PREFIX}_2.ecg", START + timedelta(seconds=1800), START + timedelta(seconds=1951), 1510),
        ]
        assert sum(f.samples for f in record.ecg_files) == len(record.leads[0].samples)
        assert record.to_dict(include_samples=False)["ecg_files"][1] == {
            "name": f"{PREFIX}_1.ecg",
            "start": "2009-09-17T08:36:06",
            "end": "2009-09-17T08:51:06",
            "samples": 9000,
            "error": "",
        }

    def test_second_recorder_chain(self, tmp_path: Path):
        prefix = "111011131235ABC-DE"
        written = [(13, 27, 37, 687), (13, 42, 37, 812), (13, 57, 37, 546), (14, 12, 37, 437),
                   (14, 27, 37, 390), (14, 42, 37, 296), (14, 57, 37, 250)]
        chain = b"".join(chain_record(900, 900 * (i + 1), (11, 10, 2011, *w), f"{prefix}_{i + 1}.ecg")
                         for i, w in enumerate(written)) + END_RECORD_2
        assert len(chain) == 8 * 276
        record, other = parse(write_recording(tmp_path, seconds=(900,) * 7 + (13,),
                                              chain=chain, prefix=prefix))
        assert other == []
        chunks = record.raw_metadata["chunks"]
        assert [c["name"] for c in chunks] == chunk_names(8, prefix)
        assert [c["start_s"] for c in chunks] == [900 * i for i in range(8)]
        assert chunks[-1]["end_s"] == 6313
        assert chunks[-1]["samples"] == 130
        assert record.raw_metadata["end_written_at"] == datetime(2011, 10, 11, 14, 57, 50, 937000)
        assert record.recording.duration == timedelta(seconds=6313)
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(6313))

    def test_third_recorder_chain(self, tmp_path: Path):
        prefix = "110801130101ABC-DE"
        written = [(13, 16, 8, 843), (13, 31, 8, 750), (13, 46, 8, 671), (14, 1, 8, 625),
                   (14, 16, 8, 531), (14, 31, 8, 484), (14, 46, 8, 375)]
        chain = b"".join(chain_record(900, 900 * (i + 1), (1, 8, 2011, *w), f"{prefix}_{i + 1}.ecg")
                         for i, w in enumerate(written))
        chain += chain_record(900, 6652, (1, 8, 2011, 14, 52, 0, 640), "End")
        record, other = parse(write_recording(tmp_path, seconds=(900,) * 7 + (352.3,),
                                              chain=chain, prefix=prefix))
        assert other == []
        chunks = record.raw_metadata["chunks"]
        assert [c["samples"] for c in chunks] == [9000] * 7 + [3523]
        assert [c["end_s"] for c in chunks] == [900 * i for i in range(1, 8)] + [6652]
        assert record.recording.duration == timedelta(seconds=6652.3)
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(6652.3))

    def test_file_parser(self, tmp_path: Path):
        path = write_recording(tmp_path)
        assert FileParser.detect_format(path)["parser"] == "CardionicsChainParser"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            record = FileParser.parse(path)
        assert record.file_format.name == "Cardionics Holter chain"
        assert record.source_format == "cardionics_chain"
        assert record.leads[0].units == "mV"
        np.testing.assert_allclose(record.leads[0].samples, expected_ramp(1951) / 1000)

    def test_chunk_read_alone_is_unchanged(self, tmp_path: Path):
        write_recording(tmp_path)
        record = FileParser.parse(tmp_path / f"{PREFIX}_1.ecg", auto_scale=False)
        assert record.file_format.parser == "ISHNEHolterParser"
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951)[9000:18000])


class TestChunkNames:
    def test_order_is_the_chain_order_not_the_name_order(self, tmp_path: Path):
        names = [f"{PREFIX}.ecg", "rec_9.ecg", "rec_10.ecg"]
        chain = (chain_record(900, 900, (1, 1, 2020, 0, 15, 0, 0), names[1])
                 + chain_record(900, 1800, (1, 1, 2020, 0, 30, 0, 0), names[2])
                 + END_RECORD)
        record, other = parse(write_recording(tmp_path, names=names, chain=chain))
        assert other == []
        assert [c["name"] for c in record.raw_metadata["chunks"]] == names
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_stored_folder_is_ignored(self, tmp_path: Path):
        chain = (chain_record(900, 900, (1, 1, 2020, 0, 15, 0, 0), f"C:\\DATA\\{PREFIX}_1.ecg")
                 + chain_record(900, 1800, (1, 1, 2020, 0, 30, 0, 0), f"D:/X/{PREFIX}_2.ecg")
                 + END_RECORD)
        record, _ = parse(write_recording(tmp_path, chain=chain))
        assert record.raw_metadata["chunks"][1]["name"] == f"{PREFIX}_1.ecg"
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_file_name_case_differs_from_chain(self, tmp_path: Path):
        names = [name.replace(".ecg", ".ECG") for name in chunk_names(3)]
        record, _ = parse(write_recording(tmp_path, names=names))
        found = [Path(c["filepath"]).name.lower() for c in record.raw_metadata["chunks"]]
        assert found == [name.lower() for name in names]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_files_named_with_a_dash_for_an_underscore(self, tmp_path: Path):
        # The chain lists ..ABC_DE_1.ecg, the folder holds ..ABC-DE_1.ecg
        listed = PREFIX.replace("-", "_")
        path = write_recording(tmp_path, chain=recorder_chain(listed))
        record, other = parse(path)
        assert other == [
            (f"Cardionics chain: 2 chunk(s) of {PREFIX}.chn read from a file named with "
             f"another separator (\"-\" for \"_\"), such as {PREFIX}_1.ecg for {listed}_1.ecg")]
        chunks = record.raw_metadata["chunks"]
        assert [c["name"] for c in chunks] == [f"{PREFIX}.ecg", f"{listed}_1.ecg", f"{listed}_2.ecg"]
        assert [Path(c["filepath"]).name for c in chunks] == chunk_names(3)
        assert [f.name for f in record.ecg_files] == [c["name"] for c in chunks]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_chain_named_with_an_underscore_for_a_dash(self, tmp_path: Path):
        # The first chunk has the name of the chain: ..ABC_DE.chn, read from ..ABC-DE.ecg
        listed = PREFIX.replace("-", "_")
        path = write_recording(tmp_path)
        renamed = path.rename(tmp_path / f"{listed}.chn")
        record, other = parse(renamed)
        assert other == [
            (f"Cardionics chain: 1 chunk(s) of {listed}.chn read from a file named with "
             f"another separator (\"-\" for \"_\"), such as {PREFIX}.ecg for {listed}.ecg")]
        assert [Path(c["filepath"]).name for c in record.raw_metadata["chunks"]] == chunk_names(3)
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_files_named_with_an_underscore_for_a_dash(self, tmp_path: Path):
        on_disk = PREFIX.replace("-", "_")
        path = write_recording(tmp_path, names=chunk_names(3, on_disk))
        record, other = parse(path)
        assert len(other) == 1 and "3 chunk(s)" in other[0]
        assert [Path(c["filepath"]).name for c in record.raw_metadata["chunks"]] == chunk_names(
            3, on_disk)
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_exact_name_comes_before_another_separator(self, tmp_path: Path):
        path = write_recording(tmp_path)
        other_file = tmp_path / f"{PREFIX.replace('-', '_')}_1.ecg"
        other_file.write_bytes(ishne_chunk(0, 10, START, patient_id=b"P0002"))
        record, other = parse(path)
        assert other == []
        assert Path(record.raw_metadata["chunks"][1]["filepath"]).name == f"{PREFIX}_1.ecg"

    def test_case_comes_before_another_separator(self, tmp_path: Path):
        listed = PREFIX.replace("-", "_")
        path = write_recording(tmp_path, chain=recorder_chain(listed))
        # Same name as listed in another case, next to the file with another separator
        (tmp_path / f"{listed}_1.ECG").write_bytes((tmp_path / f"{PREFIX}_1.ecg").read_bytes())
        record, other = parse(path)
        assert len(other) == 1 and "1 chunk(s)" in other[0]
        found = Path(record.raw_metadata["chunks"][1]["filepath"]).name
        assert found.lower() == f"{listed}_1.ecg".lower()

    def test_two_files_with_another_separator_is_a_missing_chunk(self, tmp_path: Path):
        # ..ABC_DE_1.ecg is listed, ..ABC-DE_1.ecg and ..ABC-DE-1.ecg both stand for it
        listed = PREFIX.replace("-", "_")
        path = write_recording(tmp_path, chain=recorder_chain(listed))
        (tmp_path / f"{PREFIX}-1.ecg").write_bytes((tmp_path / f"{PREFIX}_1.ecg").read_bytes())
        record, other = parse(path)
        assert other[0] == (f"Cardionics chain: 1 chunk(s) of {PREFIX}.chn read from a file "
                            f"named with another separator (\"-\" for \"_\"), such as "
                            f"{PREFIX}_2.ecg for {listed}_2.ecg")
        assert other[1:] == [gap_warning(f"{listed}_1.ecg", 900, MISSING)]
        assert record.raw_metadata["chunks"][1]["filepath"] is None
        assert_gaps(record, [(9000, 18000)], 1951)

    def test_folder_is_listed_once(self, tmp_path: Path, monkeypatch):
        listed = PREFIX.replace("-", "_")
        path = write_recording(tmp_path, chain=recorder_chain(listed))
        listings = []
        iterdir = Path.iterdir

        def counted(self):
            listings.append(self)
            return iterdir(self)

        monkeypatch.setattr(Path, "iterdir", counted)
        parse(path)
        assert listings == [tmp_path]

    def test_folder_is_not_listed_when_the_names_match(self, tmp_path: Path, monkeypatch):
        path = write_recording(tmp_path)

        def fail(self):
            raise AssertionError("the folder was listed")

        monkeypatch.setattr(Path, "iterdir", fail)
        record, other = parse(path)
        assert other == []
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_chain_holding_only_end(self, tmp_path: Path):
        end = chain_record(900, 600, (17, 9, 2009, 8, 31, 6, 0), "End")
        record, other = parse(write_recording(tmp_path, seconds=(600,), chain=end))
        assert other == []
        assert [c["name"] for c in record.raw_metadata["chunks"]] == [f"{PREFIX}.ecg"]
        assert record.recording.duration == timedelta(seconds=600)

    def test_recording_stopped_within_its_first_second(self, tmp_path: Path):
        end = chain_record(900, 0, (17, 9, 2009, 8, 21, 6, 0), "End")
        record, other = parse(write_recording(tmp_path, seconds=(0.5,), chain=end))
        assert other == []
        assert [(f.name, f.samples) for f in record.ecg_files] == [(f"{PREFIX}.ecg", 5)]
        assert record.ecg_files[0].end == START
        assert record.recording.duration == timedelta(seconds=0.5)

    def test_end_at_zero_checks_the_first_chunk(self, tmp_path: Path):
        end = chain_record(900, 0, (17, 9, 2009, 8, 21, 6, 0), "End")
        with pytest.raises(CorruptedFileError, match=f"{PREFIX}.ecg lasts 900000 ms, chain says 0 ms"):
            parse(write_recording(tmp_path, seconds=(900,), chain=end))

    def test_end_at_zero_after_listed_chunks(self, tmp_path: Path):
        end = chain_record(900, 0, (17, 9, 2009, 8, 21, 6, 0), "End")
        chain = recorder_chain()[:276] + end
        with pytest.raises(CorruptedFileError, match=r"decrease: \[900, 0\]"):
            parse(write_recording(tmp_path, seconds=(900, 900), chain=chain))


class TestTimeline:
    def test_chunk_headers_with_their_own_start(self, tmp_path: Path):
        record, other = parse(write_recording(tmp_path, chunk_starts=True))
        assert other == []
        assert [c["start"] for c in record.raw_metadata["chunks"]] == [
            START + timedelta(seconds=s) for s in (0, 900, 1800)]

    def test_start_time_mismatch_warns(self, tmp_path: Path):
        path = write_recording(tmp_path)
        late = START + timedelta(seconds=960)
        (tmp_path / f"{PREFIX}_1.ecg").write_bytes(ishne_chunk(9000, 9000, late))
        record, other = parse(path)
        assert len(other) == 1
        assert (f"{PREFIX}_1.ecg starts at 08:37:06, expected 08:21:06 or 08:36:06"
                in other[0])
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_chunk_lengths_within_one_second(self, tmp_path: Path):
        record, other = parse(write_recording(tmp_path, seconds=(900.5, 899.6, 151)))
        assert other == []
        assert record.recording.duration == timedelta(seconds=1951.1)

    def test_total_within_one_second(self, tmp_path: Path):
        record, other = parse(write_recording(tmp_path, seconds=(900, 900, 151.9)))
        assert other == []
        assert record.recording.duration == timedelta(seconds=1951.9)

    def test_no_end_record_warns(self, tmp_path: Path):
        chain = recorder_chain()[:2 * 276]
        record, other = parse(write_recording(tmp_path, seconds=(900, 900, 40), chain=chain))
        assert other == [(f"Cardionics chain: {PREFIX}.chn has no End record, "
                          "the recording may be incomplete")]
        assert record.raw_metadata["end_record"] is False
        assert record.raw_metadata["end_elapsed_s"] is None
        assert record.raw_metadata["chunks"][-1]["end_s"] is None
        assert record.ecg_files[-1].end == START + timedelta(seconds=1840)
        assert record.recording.duration == timedelta(seconds=1840)

    def test_trailing_bytes_warn(self, tmp_path: Path):
        _, other = parse(write_recording(tmp_path, chain=recorder_chain() + b"\x00" * 10))
        assert other == [(f"Cardionics chain: {PREFIX}.chn ends with 10 bytes that do not "
                          "form a whole record, ignored")]

    def test_records_after_end_that_do_not_continue_are_ignored(self, tmp_path: Path):
        extra = chain_record(900, 2700, (17, 9, 2009, 9, 0, 0, 0), f"{PREFIX}_3.ecg")
        record, other = parse(write_recording(tmp_path, chain=recorder_chain() + extra))
        assert other == [(f"Cardionics chain: 1 record(s) after the End record of "
                          f"{PREFIX}.chn do not continue the recording ({PREFIX}_3.ecg is "
                          "at 2700 s, the recording stopped at 1951 s), ignored")]
        assert len(record.raw_metadata["chunks"]) == 3
        assert record.raw_metadata["pauses"] == []
        assert record.raw_metadata["end_elapsed_s"] == 1951

    def test_chunk_warnings_name_the_chunk(self, tmp_path: Path):
        path = write_recording(tmp_path)
        chunk = tmp_path / f"{PREFIX}_1.ecg"
        chunk.write_bytes(chunk.read_bytes() + b"\x00")
        _, other = parse(path)
        assert len(other) == 1
        assert other[0].startswith(f"Cardionics chain: chunk {PREFIX}_1.ecg of {PREFIX}.chn: "
                                   "ISHNE: odd number of data bytes")

    def test_chunk_comments_kept(self, tmp_path: Path):
        path = write_recording(tmp_path)
        chunk = tmp_path / f"{PREFIX}_1.ecg"
        data = bytearray(chunk.read_bytes())
        note = b"lead II noisy"
        data[522:522] = note
        struct.pack_into("<i", data, 10, len(note))
        struct.pack_into("<i", data, 22, 522 + len(note))
        struct.pack_into("<H", data, 8, binascii.crc_hqx(bytes(data[10:522 + len(note)]), 0xFFFF))
        chunk.write_bytes(bytes(data))
        record, other = parse(path)
        assert other == []
        assert record.raw_metadata["chunks"][1]["annotations"] == {"comments": "lead II noisy"}
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))


class TestErrors:
    def test_short_chunk(self, tmp_path: Path):
        with pytest.raises(CorruptedFileError,
                           match=f"chunk lengths of {PREFIX}.chn do not match its times: "
                                 f"{PREFIX}_1.ecg lasts 890000 ms, chain says 900000 ms$"):
            parse(write_recording(tmp_path, seconds=(900, 890, 151)))

    def test_short_first_chunk(self, tmp_path: Path):
        with pytest.raises(CorruptedFileError,
                           match=f"{PREFIX}.ecg lasts 898000 ms, chain says 900000 ms"):
            parse(write_recording(tmp_path, seconds=(898, 900, 151)))

    def test_every_wrong_chunk_named(self, tmp_path: Path):
        with pytest.raises(CorruptedFileError,
                           match=f"{PREFIX}_1.ecg lasts 890000 ms, chain says 900000 ms, "
                                 f"{PREFIX}_2.ecg lasts 161000 ms, chain says 151000 ms"):
            parse(write_recording(tmp_path, seconds=(900, 890, 161)))

    def test_short_last_chunk(self, tmp_path: Path):
        with pytest.raises(CorruptedFileError,
                           match=f"{PREFIX}_2.ecg lasts 100000 ms, chain says 151000 ms"):
            parse(write_recording(tmp_path, seconds=(900, 900, 100)))

    def test_chunk_over_one_second(self, tmp_path: Path):
        with pytest.raises(CorruptedFileError,
                           match=f"{PREFIX}_2.ecg lasts 152200 ms, chain says 151000 ms"):
            parse(write_recording(tmp_path, seconds=(900, 900, 152.2)))

    def test_total_over_one_second(self, tmp_path: Path):
        with pytest.raises(CorruptedFileError,
                           match=f"samples of {PREFIX}.chn last 1953700 ms, "
                                 "its chunks last 1951000 ms"):
            parse(write_recording(tmp_path, seconds=(900.9, 900.9, 151.9)))

    def test_times_must_not_decrease(self, tmp_path: Path):
        chain = (chain_record(900, 1800, (1, 1, 2020, 0, 15, 0, 0), f"{PREFIX}_1.ecg")
                 + chain_record(900, 900, (1, 1, 2020, 0, 30, 0, 0), f"{PREFIX}_2.ecg")
                 + END_RECORD)
        with pytest.raises(CorruptedFileError, match=r"decrease: \[1800, 900, 1951\]"):
            parse(write_recording(tmp_path, chain=chain))

    def test_end_before_last_chunk_start(self, tmp_path: Path):
        end = bytearray(END_RECORD)
        struct.pack_into("<I", end, 4, 1700)
        chain = recorder_chain()[:2 * 276] + bytes(end)
        with pytest.raises(CorruptedFileError, match=r"decrease: \[900, 1800, 1700\]"):
            parse(write_recording(tmp_path, chain=chain))

    def test_chunk_listed_twice(self, tmp_path: Path):
        chain = (chain_record(900, 900, (1, 1, 2020, 0, 15, 0, 0), f"{PREFIX}_1.ecg")
                 + chain_record(900, 1800, (1, 1, 2020, 0, 30, 0, 0), f"{PREFIX}_1.ecg")
                 + END_RECORD)
        with pytest.raises(CorruptedFileError, match="lists a chunk twice"):
            parse(write_recording(tmp_path, chain=chain))

    def test_first_chunk_listed(self, tmp_path: Path):
        chain = (chain_record(900, 900, (1, 1, 2020, 0, 15, 0, 0), f"{PREFIX}.ecg")
                 + END_RECORD)
        with pytest.raises(CorruptedFileError, match="lists a chunk twice"):
            parse(write_recording(tmp_path, chain=chain))

    def test_listed_file_is_not_ishne(self, tmp_path: Path):
        chain = chain_record(900, 900, (1, 1, 2020, 0, 15, 0, 0), "notes.txt") + END_RECORD
        with pytest.raises(CorruptedFileError, match="not an ISHNE .ecg file"):
            parse(write_recording(tmp_path, chain=chain))

    def test_sampling_rate_differs(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}_1.ecg").write_bytes(ishne_chunk(0, 18000, START, rate=20))
        with pytest.raises(CorruptedFileError, match="sampling_rate 20"):
            parse(path)

    def test_other_patient(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}_1.ecg").write_bytes(
            ishne_chunk(9000, 9000, START, patient_id=b"P0002"))
        with pytest.raises(CorruptedFileError, match="another patient"):
            parse(path)

    def test_chunk_error_names_the_chunk(self, tmp_path: Path):
        end = chain_record(900, 600, (17, 9, 2009, 8, 31, 6, 0), "End")
        path = write_recording(tmp_path, seconds=(600,), chain=end)
        (tmp_path / f"{PREFIX}.ecg").write_bytes(b"NOTISHNE" + bytes(600))
        with pytest.raises(CorruptedFileError, match=f"chunk {PREFIX}.ecg of {PREFIX}.chn: "
                                                     "Bad ISHNE magic") as raised:
            parse(path)
        assert isinstance(raised.value.__cause__, CorruptedFileError)
        assert str(raised.value.__cause__).startswith("Bad ISHNE magic")

    def test_no_chunk_can_be_read(self, tmp_path: Path):
        path = write_recording(tmp_path)
        for name in chunk_names(3):
            overwrite_start(tmp_path / name)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(CorruptedFileError) as raised:
                CardionicsChainParser().parse(path)
        assert str(raised.value) == (f"Cardionics chain: chunk {PREFIX}.ecg of {PREFIX}.chn: "
                                     f"{BAD_MAGIC}")


class TestUnreadableChunk:
    """A chunk that is not a readable ISHNE file is a gap of NaN in the leads."""

    def test_chunk_in_the_middle(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}_1.ecg", 900)]
        assert_gaps(record, [(9000, 18000)], 1951)
        assert record.recording.date == START
        assert record.recording.duration == timedelta(seconds=1951)
        assert record.patient.patient_id == "P0001"
        assert [lead.label for lead in record.leads] == ["I", "II"]

    def test_ecg_files_and_metadata(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
        record, _ = parse(path)
        assert [(f.name, f.start, f.end, f.samples, f.error) for f in record.ecg_files] == [
            (f"{PREFIX}.ecg", START, START + timedelta(seconds=900), 9000, ""),
            (f"{PREFIX}_1.ecg", START + timedelta(seconds=900), START + timedelta(seconds=1800),
             9000, BAD_MAGIC),
            (f"{PREFIX}_2.ecg", START + timedelta(seconds=1800), START + timedelta(seconds=1951),
             1510, ""),
        ]
        assert sum(f.samples for f in record.ecg_files) == len(record.leads[0].samples)
        assert record.to_dict(include_samples=False)["ecg_files"][1]["error"] == BAD_MAGIC
        raw = record.raw_metadata
        assert raw["start_inferred_from"] is None
        chunks = raw["chunks"]
        assert [c["error"] for c in chunks] == [None, BAD_MAGIC, None]
        assert [c["first_sample"] for c in chunks] == [0, 9000, 18000]
        assert [c["samples"] for c in chunks] == [9000, 9000, 1510]
        assert [c["start"] for c in chunks] == [START, None, START]
        assert [c["start_s"] for c in chunks] == [0, 900, 1800]
        assert [c["end_s"] for c in chunks] == [900, 1800, 1951]
        assert chunks[1]["filepath"] == str(tmp_path / f"{PREFIX}_1.ecg")
        assert chunks[1]["written_at"] == datetime(2009, 9, 17, 8, 36, 18, 515000)
        assert (chunks[1]["annotations"], chunks[1]["ishne"]) == ({}, {})
        assert chunks[2]["ishne"]["checksum_valid"] is True

    def test_first_chunk_headers_with_the_recording_start(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900), start_warning(f"{PREFIX}_1.ecg")]
        assert_gaps(record, [(0, 9000)], 1951)
        assert record.recording.date == START
        assert record.recording.duration == timedelta(seconds=1951)
        assert record.raw_metadata["start_inferred_from"] == f"{PREFIX}_1.ecg"
        assert [(f.start, f.end) for f in record.ecg_files] == [
            (START + timedelta(seconds=a), START + timedelta(seconds=b))
            for a, b in ((0, 900), (900, 1800), (1800, 1951))]
        assert record.patient.patient_id == "P0001"
        assert record.patient.age == 29

    def test_first_chunk_headers_with_their_own_start(self, tmp_path: Path):
        path = write_recording(tmp_path, chunk_starts=True)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900), start_warning(f"{PREFIX}_1.ecg")]
        assert record.recording.date == START
        assert record.ecg_files[1].start == START + timedelta(seconds=900)
        assert [c["start"] for c in record.raw_metadata["chunks"]] == [
            None, START + timedelta(seconds=900), START + timedelta(seconds=1800)]

    @pytest.mark.parametrize("chunk_starts", [False, True])
    def test_first_chunk_one_chunk_left(self, tmp_path: Path, chunk_starts: bool):
        # One header does not tell what it holds: the write times of the chain do
        chain = recorder_chain()[:276] + chain_record(900, 1051, (17, 9, 2009, 8, 38, 49, 0), "End")
        path = write_recording(tmp_path, seconds=(900, 151), chain=chain,
                               chunk_starts=chunk_starts)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900), start_warning(f"{PREFIX}_1.ecg")]
        assert record.recording.date == START
        assert_gaps(record, [(0, 9000)], 1051)

    @pytest.mark.parametrize("chunk_starts", [False, True])
    def test_first_two_chunks(self, tmp_path: Path, chunk_starts: bool):
        path = write_recording(tmp_path, chunk_starts=chunk_starts)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900), gap_warning(f"{PREFIX}_1.ecg", 900),
                         start_warning(f"{PREFIX}_2.ecg")]
        assert record.recording.date == START
        assert_gaps(record, [(0, 18000)], 1951)
        assert record.ecg_files[2].start == START + timedelta(seconds=1800)

    def test_first_chunk_headers_that_disagree(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        late = START + timedelta(seconds=60)
        (tmp_path / f"{PREFIX}_2.ecg").write_bytes(ishne_chunk(18000, 1510, late))
        record, other = parse(path)
        assert other[:2] == [gap_warning(f"{PREFIX}.ecg", 900), start_warning(f"{PREFIX}_1.ecg")]
        assert len(other) == 3
        assert f"{PREFIX}_2.ecg starts at 08:22:06, expected 08:21:06 or 08:51:06" in other[2]
        assert record.recording.date == START

    def test_first_chunk_no_start_in_the_other_headers(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        remove_start_time(tmp_path / f"{PREFIX}_1.ecg")
        remove_start_time(tmp_path / f"{PREFIX}_2.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900), START_UNKNOWN]
        assert record.recording.date is None
        assert record.raw_metadata["start_inferred_from"] is None
        assert [(f.start, f.end) for f in record.ecg_files] == [(None, None)] * 3
        assert_gaps(record, [(0, 9000)], 1951)

    def test_first_chunk_one_header_and_no_write_time(self, tmp_path: Path):
        chain = (chain_record(900, 900, (0, 0, 0, 0, 0, 0, 0), f"{PREFIX}_1.ecg")
                 + chain_record(900, 1051, (0, 0, 0, 0, 0, 0, 0), "End"))
        path = write_recording(tmp_path, seconds=(900, 151), chain=chain)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900), START_UNKNOWN]
        assert record.recording.date is None
        assert record.raw_metadata["chunks"][1]["start"] == START

    def test_last_chunk(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}_2.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}_2.ecg", 151)]
        assert_gaps(record, [(18000, 19510)], 1951)
        assert record.recording.duration == timedelta(seconds=1951)
        last = record.ecg_files[2]
        assert (last.start, last.end, last.samples) == (
            START + timedelta(seconds=1800), START + timedelta(seconds=1951), 1510)

    def test_last_chunk_without_end_record(self, tmp_path: Path):
        chain = recorder_chain()[:2 * 276]
        path = write_recording(tmp_path, seconds=(900, 900, 40), chain=chain)
        overwrite_start(tmp_path / f"{PREFIX}_2.ecg", size=600)
        record, other = parse(path)
        assert other == [
            f"Cardionics chain: {PREFIX}.chn has no End record, the recording may be incomplete",
            (f"Cardionics chain: chunk {PREFIX}_2.ecg of {PREFIX}.chn cannot be read and "
             f"its length is unknown, it is left out: {BAD_MAGIC}"),
        ]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1800))
        assert record.recording.duration == timedelta(seconds=1800)
        last = record.ecg_files[2]
        assert (last.start, last.end, last.samples, last.error) == (
            START + timedelta(seconds=1800), None, 0, BAD_MAGIC)
        assert record.raw_metadata["chunks"][2]["first_sample"] == 18000

    def test_several_gaps(self, tmp_path: Path):
        chain = b"".join(chain_record(900, 900 * i, (17, 9, 2009, 8, 21 + 15 * i, 18, 0),
                                      f"{PREFIX}_{i}.ecg") for i in range(1, 5))
        chain += chain_record(900, 3700, (17, 9, 2009, 9, 22, 46, 0), "End")
        path = write_recording(tmp_path, seconds=(900, 900, 900, 900, 100), chain=chain)
        overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
        overwrite_start(tmp_path / f"{PREFIX}_3.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}_1.ecg", 900), gap_warning(f"{PREFIX}_3.ecg", 900)]
        assert_gaps(record, [(9000, 18000), (27000, 36000)], 3700)
        assert [bool(f.error) for f in record.ecg_files] == [False, True, False, True, False]
        assert [f.samples for f in record.ecg_files] == [9000, 9000, 9000, 9000, 1000]
        assert [c["first_sample"] for c in record.raw_metadata["chunks"]] == [
            0, 9000, 18000, 27000, 36000]

    def test_file_that_is_not_ishne_at_all(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}_1.ecg").write_bytes(b"short")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}_1.ecg", 900,
                                     "File too small to be ISHNE Holter: 5 bytes")]
        assert_gaps(record, [(9000, 18000)], 1951)

    def test_invalid_header_after_the_magic(self, tmp_path: Path):
        path = write_recording(tmp_path)
        chunk = tmp_path / f"{PREFIX}_1.ecg"
        data = bytearray(chunk.read_bytes())
        struct.pack_into("<h", data, 156, 40)
        chunk.write_bytes(bytes(data))
        record, other = parse(path)
        assert len(other) == 2
        assert "ISHNE checksum mismatch" in other[0]
        assert other[1] == gap_warning(
            f"{PREFIX}_1.ecg", 900, "Invalid ISHNE header: lead count is 40, spec allows 1 to 12")
        assert_gaps(record, [(9000, 18000)], 1951)

    def test_other_decoding_failure_still_raises(self, tmp_path: Path, monkeypatch):
        path = write_recording(tmp_path)
        read = ishne_holter.ISHNEHolterParser.parse

        def fail_on_one(self, file_path):
            if Path(file_path).name == f"{PREFIX}_1.ecg":
                raise ValueError("boom")
            return read(self, file_path)

        monkeypatch.setattr(ishne_holter.ISHNEHolterParser, "parse", fail_on_one)
        # Not a damaged file: it is not turned into a gap
        with pytest.raises(CorruptedFileError, match=f"chunk {PREFIX}_1.ecg of {PREFIX}.chn: "
                                                     "cannot decode: ValueError: boom"):
            parse(path)

    def test_file_that_cannot_be_opened_still_raises(self, tmp_path: Path, monkeypatch):
        path = write_recording(tmp_path)
        read = ishne_holter.ISHNEHolterParser.parse

        def fail_on_one(self, file_path):
            if Path(file_path).name == f"{PREFIX}_1.ecg":
                raise PermissionError("denied")
            return read(self, file_path)

        monkeypatch.setattr(ishne_holter.ISHNEHolterParser, "parse", fail_on_one)
        with pytest.raises(PermissionError, match="denied"):
            parse(path)

    def test_other_chunks_still_checked_for_length(self, tmp_path: Path):
        path = write_recording(tmp_path, seconds=(900, 890, 151))
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        with pytest.raises(CorruptedFileError,
                           match=f"chunk lengths of {PREFIX}.chn do not match its times: "
                                 f"{PREFIX}_1.ecg lasts 890000 ms, chain says 900000 ms$"):
            parse(path)

    def test_other_chunks_still_checked_against_each_other(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        (tmp_path / f"{PREFIX}_2.ecg").write_bytes(
            ishne_chunk(18000, 1510, START, patient_id=b"P0002"))
        with pytest.raises(CorruptedFileError,
                           match=f"chunk {PREFIX}_2.ecg of {PREFIX}.chn holds another patient "
                                 rf"\(patient_id differs from {PREFIX}_1.ecg\)"):
            parse(path)

    def test_start_time_mismatch_after_a_gap_warns(self, tmp_path: Path):
        path = write_recording(tmp_path, chunk_starts=True)
        overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
        late = START + timedelta(seconds=1860)
        (tmp_path / f"{PREFIX}_2.ecg").write_bytes(ishne_chunk(18000, 1510, late))
        _, other = parse(path)
        assert len(other) == 2
        assert other[0] == gap_warning(f"{PREFIX}_1.ecg", 900)
        assert (f"{PREFIX}_2.ecg starts at 08:52:06, expected 08:21:06 or 08:51:06"
                in other[1])

    def test_gap_longer_than_a_chunk(self, tmp_path: Path):
        chain = (recorder_chain()[:276]
                 + chain_record(900, 5000, (17, 9, 2009, 9, 44, 18, 0), f"{PREFIX}_2.ecg")
                 + chain_record(900, 5151, (17, 9, 2009, 9, 46, 49, 0), "End"))
        path = write_recording(tmp_path, chain=chain)
        overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
        with pytest.raises(CorruptedFileError,
                           match=f"chunk {PREFIX}_1.ecg of {PREFIX}.chn cannot be read and the "
                                 "chain gives it 4100 s, more than the 900 s of a chunk: "
                                 "Bad ISHNE magic"):
            parse(path)

    def test_gap_of_the_first_chunk_longer_than_a_chunk(self, tmp_path: Path):
        # The first chunk has no chain record: the chunk length is that of the other records
        chain = (chain_record(900, 5000, (17, 9, 2009, 9, 44, 18, 0), f"{PREFIX}_1.ecg")
                 + chain_record(900, 5151, (17, 9, 2009, 9, 46, 49, 0), "End"))
        path = write_recording(tmp_path, seconds=(900, 151), chain=chain)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        with pytest.raises(CorruptedFileError,
                           match=f"chunk {PREFIX}.ecg of {PREFIX}.chn cannot be read and the "
                                 "chain gives it 5000 s, more than the 900 s of a chunk"):
            parse(path)

    def test_gap_limit_without_chunk_length_in_the_chain(self, tmp_path: Path):
        # No chunk length in the chain: the longest chunk read gives the limit
        chain = (chain_record(0, 900, (17, 9, 2009, 8, 36, 18, 515), f"{PREFIX}_1.ecg")
                 + chain_record(0, 5000, (17, 9, 2009, 9, 44, 18, 0), f"{PREFIX}_2.ecg")
                 + chain_record(0, 5151, (17, 9, 2009, 9, 46, 49, 0), "End"))
        path = write_recording(tmp_path, chain=chain)
        overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
        with pytest.raises(CorruptedFileError, match="gives it 4100 s, more than the 900 s"):
            parse(path)

    def test_first_chunk_one_header_far_from_the_chain_times(self, tmp_path: Path):
        chain = (chain_record(900, 900, (18, 9, 2009, 20, 0, 0, 0), f"{PREFIX}_1.ecg")
                 + chain_record(900, 1051, (18, 9, 2009, 20, 2, 31, 0), "End"))
        path = write_recording(tmp_path, seconds=(900, 151), chain=chain)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900), START_UNKNOWN]
        assert record.recording.date is None
        assert record.raw_metadata["start_inferred_from"] is None

    def test_file_parser(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            record = FileParser.parse(path)
        assert [str(w.message) for w in caught] == [
            gap_warning(f"{PREFIX}.ecg", 900), start_warning(f"{PREFIX}_1.ecg")]
        assert all(w.filename == __file__ for w in caught)
        assert record.file_format.parser == "CardionicsChainParser"
        assert record.recording.date == START
        samples = record.leads[0].samples
        assert record.leads[0].units == "mV"
        assert np.isnan(samples[:9000]).all()
        assert not np.isnan(samples[9000:]).any()
        np.testing.assert_allclose(samples[9000:], expected_ramp(1951)[9000:] / 1000)
        first = record.ecg_files[0]
        assert (first.start, first.end, first.samples, first.error) == (
            START, START + timedelta(seconds=900), 9000, BAD_MAGIC)
        assert record.to_dict(include_samples=False)["recording"]["date"] == "2009-09-17T08:21:06"


MISSING = "file is missing"


class TestMissingChunk:
    """A chunk whose file is not in the folder is a gap, sized like an unreadable chunk."""

    def test_chunk_in_the_middle(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}_1.ecg").unlink()
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}_1.ecg", 900, MISSING)]
        assert_gaps(record, [(9000, 18000)], 1951)
        assert record.recording.date == START
        assert record.patient.patient_id == "P0001"

    def test_ecg_files_and_metadata(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}_1.ecg").unlink()
        record, _ = parse(path)
        assert [(f.name, f.start, f.end, f.samples, f.error) for f in record.ecg_files] == [
            (f"{PREFIX}.ecg", START, START + timedelta(seconds=900), 9000, ""),
            (f"{PREFIX}_1.ecg", START + timedelta(seconds=900), START + timedelta(seconds=1800),
             9000, MISSING),
            (f"{PREFIX}_2.ecg", START + timedelta(seconds=1800), START + timedelta(seconds=1951),
             1510, ""),
        ]
        chunks = record.raw_metadata["chunks"]
        assert [c["error"] for c in chunks] == [None, MISSING, None]
        assert [c["filepath"] for c in chunks] == [
            str(tmp_path / f"{PREFIX}.ecg"), None, str(tmp_path / f"{PREFIX}_2.ecg")]
        assert [c["first_sample"] for c in chunks] == [0, 9000, 18000]
        assert [c["samples"] for c in chunks] == [9000, 9000, 1510]
        assert chunks[1]["start"] is None
        assert (chunks[1]["annotations"], chunks[1]["ishne"]) == ({}, {})
        assert record.to_dict(include_samples=False)["ecg_files"][1]["error"] == MISSING

    def test_first_chunk(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}.ecg").unlink()
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900, MISSING),
                         start_warning(f"{PREFIX}_1.ecg")]
        assert_gaps(record, [(0, 9000)], 1951)
        assert record.recording.date == START
        assert record.raw_metadata["start_inferred_from"] == f"{PREFIX}_1.ecg"
        assert record.patient.patient_id == "P0001"

    def test_last_chunk(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}_2.ecg").unlink()
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}_2.ecg", 151, MISSING)]
        assert_gaps(record, [(18000, 19510)], 1951)
        assert record.recording.duration == timedelta(seconds=1951)

    def test_last_chunk_without_end_record(self, tmp_path: Path):
        # Its length is unknown: it is left out, as an unreadable chunk is
        chain = recorder_chain()[:2 * 276]
        path = write_recording(tmp_path, seconds=(900, 900, 40), chain=chain)
        (tmp_path / f"{PREFIX}_2.ecg").unlink()
        record, other = parse(path)
        assert other == [
            f"Cardionics chain: {PREFIX}.chn has no End record, the recording may be incomplete",
            (f"Cardionics chain: chunk {PREFIX}_2.ecg of {PREFIX}.chn cannot be read and "
             f"its length is unknown, it is left out: {MISSING}"),
        ]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1800))
        last = record.ecg_files[2]
        assert (last.start, last.end, last.samples, last.error) == (
            START + timedelta(seconds=1800), None, 0, MISSING)

    def test_missing_and_unreadable_chunks(self, tmp_path: Path):
        path = write_recording(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}.ecg")
        (tmp_path / f"{PREFIX}_2.ecg").unlink()
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}.ecg", 900),
                         gap_warning(f"{PREFIX}_2.ecg", 151, MISSING),
                         start_warning(f"{PREFIX}_1.ecg")]
        assert_gaps(record, [(0, 9000), (18000, 19510)], 1951)
        assert [f.error for f in record.ecg_files] == [BAD_MAGIC, "", MISSING]

    def test_gap_longer_than_a_chunk(self, tmp_path: Path):
        chain = (recorder_chain()[:276]
                 + chain_record(900, 5000, (17, 9, 2009, 9, 44, 18, 0), f"{PREFIX}_2.ecg")
                 + chain_record(900, 5151, (17, 9, 2009, 9, 46, 49, 0), "End"))
        path = write_recording(tmp_path, chain=chain)
        (tmp_path / f"{PREFIX}_1.ecg").unlink()
        with pytest.raises(CorruptedFileError,
                           match=f"chunk {PREFIX}_1.ecg of {PREFIX}.chn cannot be read and the "
                                 f"chain gives it 4100 s, more than the 900 s of a chunk: {MISSING}"):
            parse(path)

    def test_other_chunks_still_checked(self, tmp_path: Path):
        path = write_recording(tmp_path, seconds=(900, 890, 151))
        (tmp_path / f"{PREFIX}.ecg").unlink()
        with pytest.raises(CorruptedFileError,
                           match=f"{PREFIX}_1.ecg lasts 890000 ms, chain says 900000 ms$"):
            parse(path)

    def test_every_chunk_missing_raises(self, tmp_path: Path):
        path = write_recording(tmp_path)
        for name in chunk_names(3):
            (tmp_path / name).unlink()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(CorruptedFileError) as raised:
                CardionicsChainParser().parse(path)
        assert str(raised.value) == (f"Cardionics chain: chunk {PREFIX}.ecg of {PREFIX}.chn "
                                     "is missing")

    def test_no_chunk_left_to_read_raises(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}.ecg").unlink()
        overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
        (tmp_path / f"{PREFIX}_2.ecg").unlink()
        with pytest.raises(CorruptedFileError, match=f"chunk {PREFIX}.ecg of .* is missing"):
            parse(path)

    def test_file_parser(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}_1.ecg").unlink()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            record = FileParser.parse(path)
        assert [str(w.message) for w in caught] == [gap_warning(f"{PREFIX}_1.ecg", 900, MISSING)]
        assert all(w.filename == __file__ for w in caught)
        samples = record.leads[0].samples
        assert np.isnan(samples[9000:18000]).all()
        assert not np.isnan(samples[:9000]).any() and not np.isnan(samples[18000:]).any()


def damage_patient_id(path: Path, checksum: bytes | None = None) -> None:
    """Overwrite the patient ID of a chunk header. Its checksum is then wrong, unless given."""
    data = bytearray(path.read_bytes())
    data[108:113] = b"XXXXX"
    if checksum is not None:
        data[8:10] = checksum
    path.write_bytes(bytes(data))


def remove_checksum(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[8:10] = b"\x00\x00"
    path.write_bytes(bytes(data))


class TestDamagedHeader:
    """A header that can be read but has a wrong checksum and differs from the others."""

    ERROR = "damaged header (wrong checksum), holds another patient (patient_id differs from {})"

    def test_chunk_in_the_middle(self, tmp_path: Path):
        path = write_recording(tmp_path)
        damage_patient_id(tmp_path / f"{PREFIX}_1.ecg")
        record, other = parse(path)
        error = self.ERROR.format(f"{PREFIX}.ecg")
        assert len(other) == 2
        assert "ISHNE checksum mismatch" in other[0]
        assert other[1] == gap_warning(f"{PREFIX}_1.ecg", 900, error)
        assert_gaps(record, [(9000, 18000)], 1951)
        assert record.patient.patient_id == "P0001"
        assert record.ecg_files[1].error == error

    def test_first_chunk_is_not_the_reference(self, tmp_path: Path):
        path = write_recording(tmp_path)
        damage_patient_id(tmp_path / f"{PREFIX}.ecg")
        record, other = parse(path)
        error = self.ERROR.format(f"{PREFIX}_1.ecg")
        assert len(other) == 3
        assert "ISHNE checksum mismatch" in other[0]
        assert other[1:] == [gap_warning(f"{PREFIX}.ecg", 900, error),
                             start_warning(f"{PREFIX}_1.ecg")]
        assert_gaps(record, [(0, 9000)], 1951)
        assert record.patient.patient_id == "P0001"
        assert record.recording.date == START

    def test_wrong_checksum_alone_is_kept(self, tmp_path: Path):
        path = write_recording(tmp_path)
        chunk = tmp_path / f"{PREFIX}_1.ecg"
        data = bytearray(chunk.read_bytes())
        data[8:10] = b"\x12\x34"
        chunk.write_bytes(bytes(data))
        record, other = parse(path)
        assert len(other) == 1 and "ISHNE checksum mismatch" in other[0]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_right_checksum_still_raises(self, tmp_path: Path):
        path = write_recording(tmp_path)
        (tmp_path / f"{PREFIX}_1.ecg").write_bytes(
            ishne_chunk(9000, 9000, START, patient_id=b"P0002"))
        with pytest.raises(CorruptedFileError, match="another patient"):
            parse(path)

    def test_no_stored_checksum_still_raises(self, tmp_path: Path):
        path = write_recording(tmp_path)
        damage_patient_id(tmp_path / f"{PREFIX}_1.ecg", checksum=b"\x00\x00")
        with pytest.raises(CorruptedFileError, match="another patient"):
            parse(path)

    def test_no_chunk_with_a_right_checksum_still_raises(self, tmp_path: Path):
        # Nothing shows that the recorder writes right checksums: a wrong one tells nothing
        path = write_recording(tmp_path)
        for name in chunk_names(3):
            remove_checksum(tmp_path / name)
        damage_patient_id(tmp_path / f"{PREFIX}_1.ecg", checksum=b"\x12\x34")
        with pytest.raises(CorruptedFileError,
                           match=rf"{PREFIX}_1.ecg of {PREFIX}.chn holds another patient "
                                 rf"\(patient_id differs from {PREFIX}.ecg\)"):
            parse(path)

    def test_other_settings(self, tmp_path: Path):
        path = write_recording(tmp_path)
        chunk = tmp_path / f"{PREFIX}_2.ecg"
        data = bytearray(chunk.read_bytes())
        struct.pack_into("<h", data, 206, 2500)
        chunk.write_bytes(bytes(data))
        record, other = parse(path)
        assert other[-1] == gap_warning(
            f"{PREFIX}_2.ecg", 151,
            f"damaged header (wrong checksum), lead I has resolution 2.5, {PREFIX}.ecg has 1.0")
        assert_gaps(record, [(18000, 19510)], 1951)


def parse_header(path: Path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        record = CardionicsChainParser(read_samples=False).parse(path)
    return record, [str(w.message) for w in caught]


def without_samples(record) -> tuple[dict, dict]:
    """What a record holds besides its samples: its dictionary and its raw metadata."""
    data = record.to_dict(include_samples=False)
    for lead in data["leads"]:
        del lead["sample_count"]
    raw = dict(record.raw_metadata)
    raw["chunks"] = [
        chunk | {"ishne": {k: v for k, v in chunk["ishne"].items() if k != "lead_fault_samples"}}
        for chunk in raw["chunks"]]
    return data, raw


def recording(tmp_path: Path) -> Path:
    return write_recording(tmp_path)


def chunk_headers_with_their_own_start(tmp_path: Path) -> Path:
    return write_recording(tmp_path, chunk_starts=True)


def lengths_within_one_second(tmp_path: Path) -> Path:
    return write_recording(tmp_path, seconds=(900.5, 899.6, 151.9))


def no_end_record(tmp_path: Path) -> Path:
    return write_recording(tmp_path, seconds=(900, 900, 40), chain=recorder_chain()[:2 * 276])


def stopped_within_its_first_second(tmp_path: Path) -> Path:
    end = chain_record(900, 0, (17, 9, 2009, 8, 21, 6, 0), "End")
    return write_recording(tmp_path, seconds=(0.5,), chain=end)


def chunk_with_an_odd_byte(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    chunk = tmp_path / f"{PREFIX}_1.ecg"
    chunk.write_bytes(chunk.read_bytes() + b"\x00")
    return path


def late_chunk(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    late = START + timedelta(seconds=960)
    (tmp_path / f"{PREFIX}_1.ecg").write_bytes(ishne_chunk(9000, 9000, late))
    return path


def files_with_another_separator(tmp_path: Path) -> Path:
    return write_recording(tmp_path, chain=recorder_chain(PREFIX.replace("-", "_")))


def gap_in_the_middle(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
    return path


def gap_at_the_start(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    overwrite_start(tmp_path / f"{PREFIX}.ecg")
    return path


def gap_at_the_start_chunk_starts(tmp_path: Path) -> Path:
    path = write_recording(tmp_path, chunk_starts=True)
    overwrite_start(tmp_path / f"{PREFIX}.ecg")
    return path


def gap_at_the_start_one_chunk_left(tmp_path: Path) -> Path:
    chain = recorder_chain()[:276] + chain_record(900, 1051, (17, 9, 2009, 8, 38, 49, 0), "End")
    path = write_recording(tmp_path, seconds=(900, 151), chain=chain, chunk_starts=True)
    overwrite_start(tmp_path / f"{PREFIX}.ecg")
    return path


def gap_at_the_start_and_no_start_time(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    overwrite_start(tmp_path / f"{PREFIX}.ecg")
    remove_start_time(tmp_path / f"{PREFIX}_1.ecg")
    remove_start_time(tmp_path / f"{PREFIX}_2.ecg")
    return path


def gap_at_the_end(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    overwrite_start(tmp_path / f"{PREFIX}_2.ecg")
    return path


def gap_at_the_end_without_end_record(tmp_path: Path) -> Path:
    path = no_end_record(tmp_path)
    overwrite_start(tmp_path / f"{PREFIX}_2.ecg", size=600)
    return path


def damaged_header(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    damage_patient_id(tmp_path / f"{PREFIX}.ecg")
    return path


def missing_chunk(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    (tmp_path / f"{PREFIX}_1.ecg").unlink()
    return path


def missing_first_chunk(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    (tmp_path / f"{PREFIX}.ecg").unlink()
    return path


def missing_last_chunk_without_end_record(tmp_path: Path) -> Path:
    path = no_end_record(tmp_path)
    (tmp_path / f"{PREFIX}_2.ecg").unlink()
    return path


def every_chunk_missing(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    for name in chunk_names(3):
        (tmp_path / name).unlink()
    return path


def missing_chunk_longer_than_a_chunk(tmp_path: Path) -> Path:
    path = gap_longer_than_a_chunk(tmp_path)
    (tmp_path / f"{PREFIX}_1.ecg").unlink()
    return path


def short_chunk(tmp_path: Path) -> Path:
    return write_recording(tmp_path, seconds=(900, 890, 151))


def total_over_one_second(tmp_path: Path) -> Path:
    return write_recording(tmp_path, seconds=(900.9, 900.9, 151.9))


def other_patient(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    (tmp_path / f"{PREFIX}_1.ecg").write_bytes(ishne_chunk(9000, 9000, START, patient_id=b"P0002"))
    return path


def other_sampling_rate(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    (tmp_path / f"{PREFIX}_1.ecg").write_bytes(ishne_chunk(0, 18000, START, rate=20))
    return path


def no_chunk_can_be_read(tmp_path: Path) -> Path:
    path = write_recording(tmp_path)
    for name in chunk_names(3):
        overwrite_start(tmp_path / name)
    return path


def gap_longer_than_a_chunk(tmp_path: Path) -> Path:
    chain = (recorder_chain()[:276]
             + chain_record(900, 5000, (17, 9, 2009, 9, 44, 18, 0), f"{PREFIX}_2.ecg")
             + chain_record(900, 5151, (17, 9, 2009, 9, 46, 49, 0), "End"))
    path = write_recording(tmp_path, chain=chain)
    overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
    return path


def gap_and_short_chunk(tmp_path: Path) -> Path:
    path = write_recording(tmp_path, seconds=(900, 890, 151))
    overwrite_start(tmp_path / f"{PREFIX}.ecg")
    return path


def end_record(elapsed: int, written: tuple) -> bytes:
    return chain_record(900, elapsed, written, "End")


# A recording stopped after 18 s and resumed 53.5 s later, for 1000 s more
PAUSE_WARNING = (f"Cardionics chain: the recording of {PREFIX}.chn stops and resumes 1 time(s), "
                 "the 53.5 s it is stopped are filled with NaN")


def false_start_chain(resumed: tuple = (17, 9, 2009, 8, 22, 17, 500)) -> bytes:
    return (end_record(18, (17, 9, 2009, 8, 21, 24, 0))
            + chain_record(900, 18, resumed, f"{PREFIX}_1.ecg")
            + chain_record(900, 918, (17, 9, 2009, 8, 37, 17, 500), f"{PREFIX}_2.ecg")
            + end_record(1018, (17, 9, 2009, 8, 38, 57, 500)))


def false_start(tmp_path: Path) -> Path:
    return write_recording(tmp_path, seconds=(18, 900, 100), chain=false_start_chain())


def false_start_chunk_starts(tmp_path: Path) -> Path:
    """Each chunk header holds the start of its chunk, which comes after the pause."""
    path = false_start(tmp_path)
    for name, first, samples, after in ((f"{PREFIX}_1.ecg", 180, 9000, 71.5),
                                        (f"{PREFIX}_2.ecg", 9180, 1000, 971.5)):
        (tmp_path / name).write_bytes(ishne_chunk(first, samples, START + timedelta(seconds=after)))
    return path


def stopped_as_a_chunk_starts(tmp_path: Path) -> Path:
    """End written at the time the last chunk starts: that chunk holds almost nothing."""
    chain = recorder_chain()[:2 * 276] + end_record(1800, (17, 9, 2009, 8, 51, 18, 600))
    return write_recording(tmp_path, seconds=(900, 900, 0.1), chain=chain)


def stops_in_a_row(tmp_path: Path) -> Path:
    """Stops and short restarts: two End records in a row, and a chunk of no length."""
    chain = (end_record(356, (17, 9, 2009, 8, 27, 8, 0))
             + chain_record(900, 356, (17, 9, 2009, 8, 27, 10, 0), f"{PREFIX}_1.ecg")
             + end_record(360, (17, 9, 2009, 8, 27, 14, 0))
             + chain_record(900, 360, (17, 9, 2009, 8, 27, 19, 0), f"{PREFIX}_2.ecg")
             + end_record(365, (17, 9, 2009, 8, 27, 24, 0))
             + end_record(365, (17, 9, 2009, 8, 27, 26, 0))
             + chain_record(900, 365, (17, 9, 2009, 8, 27, 27, 500), f"{PREFIX}_3.ecg")
             + chain_record(900, 365, (17, 9, 2009, 8, 27, 27, 700), f"{PREFIX}_4.ecg")
             + end_record(368, (17, 9, 2009, 8, 27, 30, 700)))
    return write_recording(tmp_path, seconds=(356, 4, 5, 0.2, 3), chain=chain)


def resumed_without_end_record(tmp_path: Path) -> Path:
    return write_recording(tmp_path, seconds=(18, 900, 40), chain=false_start_chain()[:3 * 276])


def pause_of_unknown_length(tmp_path: Path) -> Path:
    """The record of the chunk that resumes is written before the End record."""
    chain = false_start_chain(resumed=(17, 9, 2009, 8, 21, 20, 0))
    return write_recording(tmp_path, seconds=(18, 900, 100), chain=chain)


def gap_after_a_pause(tmp_path: Path) -> Path:
    path = false_start(tmp_path)
    overwrite_start(tmp_path / f"{PREFIX}_1.ecg")
    return path


def false_start_that_cannot_be_read(tmp_path: Path) -> Path:
    path = false_start(tmp_path)
    overwrite_start(tmp_path / f"{PREFIX}.ecg", size=600)
    return path


def with_pauses(samples: np.ndarray, pauses: list[tuple[int, int]]) -> np.ndarray:
    """*samples* with *count* NaN before the sample *index*, for each (index, count)."""
    where = np.repeat([index for index, _ in pauses], [count for _, count in pauses])
    return np.insert(samples, where, np.nan)


class TestStoppedAndResumed:
    """An End record is a stop: the recording can resume in the same chain."""

    def test_samples_keep_their_time(self, tmp_path: Path):
        record, other = parse(false_start(tmp_path))
        assert other == [PAUSE_WARNING]
        expected = with_pauses(expected_ramp(1018), [(180, 535)])
        np.testing.assert_array_equal(record.leads[0].samples, expected)
        np.testing.assert_array_equal(record.leads[1].samples, -expected)
        assert record.recording.date == START
        assert record.recording.duration == timedelta(seconds=1071.5)

    def test_ecg_files_and_metadata(self, tmp_path: Path):
        record, _ = parse(false_start(tmp_path))
        resumed = START + timedelta(seconds=71.5)
        assert [(f.name, f.start, f.end, f.samples, f.error) for f in record.ecg_files] == [
            (f"{PREFIX}.ecg", START, START + timedelta(seconds=18), 180, ""),
            (f"{PREFIX}_1.ecg", resumed, resumed + timedelta(seconds=900), 9000, ""),
            (f"{PREFIX}_2.ecg", resumed + timedelta(seconds=900),
             resumed + timedelta(seconds=1000), 1000, ""),
        ]
        raw = record.raw_metadata
        assert [c["first_sample"] for c in raw["chunks"]] == [0, 715, 9715]
        # The chain times count recorded time, not the pause
        assert [(c["start_s"], c["end_s"]) for c in raw["chunks"]] == [
            (0, 18), (18, 918), (918, 1018)]
        assert raw["pauses"] == [{
            "before": f"{PREFIX}_1.ecg",
            "elapsed_s": 18,
            "seconds": 53.5,
            "first_sample": 180,
            "samples": 535,
            "stopped_at": datetime(2009, 9, 17, 8, 21, 24),
            "resumed_at": datetime(2009, 9, 17, 8, 22, 17, 500000),
        }]
        assert raw["end_record"] is True
        assert raw["end_elapsed_s"] == 1018
        assert raw["end_written_at"] == datetime(2009, 9, 17, 8, 38, 57, 500000)
        paused = sum(pause["samples"] for pause in raw["pauses"])
        assert sum(f.samples for f in record.ecg_files) + paused == len(record.leads[0].samples)

    def test_chunk_headers_with_their_own_start(self, tmp_path: Path):
        record, other = parse(false_start_chunk_starts(tmp_path))
        assert other == [PAUSE_WARNING]
        assert record.recording.duration == timedelta(seconds=1071.5)

    def test_chunk_header_that_does_not_count_the_pause_warns(self, tmp_path: Path):
        path = false_start(tmp_path)
        (tmp_path / f"{PREFIX}_1.ecg").write_bytes(
            ishne_chunk(180, 9000, START + timedelta(seconds=18)))
        _, other = parse(path)
        assert other[0] == PAUSE_WARNING
        assert len(other) == 2
        assert f"{PREFIX}_1.ecg starts at 08:21:24, expected 08:21:06 or 08:22:17" in other[1]

    def test_stopped_as_a_chunk_starts(self, tmp_path: Path):
        record, other = parse(stopped_as_a_chunk_starts(tmp_path))
        assert other == []
        assert [(f.name, f.samples) for f in record.ecg_files] == [
            (f"{PREFIX}.ecg", 9000), (f"{PREFIX}_1.ecg", 9000), (f"{PREFIX}_2.ecg", 1)]
        assert record.ecg_files[-1].start == record.ecg_files[-1].end
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1800.1))
        assert record.raw_metadata["pauses"] == []

    def test_stopped_as_a_chunk_starts_and_no_sample_written(self, tmp_path: Path):
        path = stopped_as_a_chunk_starts(tmp_path)
        (tmp_path / f"{PREFIX}_2.ecg").write_bytes(ishne_chunk(18000, 0, START))
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}_2.ecg", 0,
                                     "ISHNE file holds no complete sample frame for 2 leads")]
        assert [f.samples for f in record.ecg_files] == [9000, 9000, 0]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1800))

    def test_chunk_of_no_length_must_hold_no_more_than_a_second(self, tmp_path: Path):
        chain = recorder_chain()[:2 * 276] + end_record(1800, (17, 9, 2009, 8, 51, 18, 600))
        with pytest.raises(CorruptedFileError,
                           match=f"{PREFIX}_2.ecg lasts 151000 ms, chain says 0 ms"):
            parse(write_recording(tmp_path, chain=chain))

    def test_stops_in_a_row(self, tmp_path: Path):
        record, other = parse(stops_in_a_row(tmp_path))
        assert other == [(f"Cardionics chain: the recording of {PREFIX}.chn stops and resumes "
                          "3 time(s), the 10.5 s it is stopped are filled with NaN")]
        assert [(f.name, f.samples) for f in record.ecg_files] == [
            (f"{PREFIX}.ecg", 3560), (f"{PREFIX}_1.ecg", 40), (f"{PREFIX}_2.ecg", 50),
            (f"{PREFIX}_3.ecg", 2), (f"{PREFIX}_4.ecg", 30)]
        # The pause is counted from the first of two End records in a row
        assert [(p["before"], p["seconds"], p["first_sample"]) for p in record.raw_metadata["pauses"]] == [
            (f"{PREFIX}_1.ecg", 2.0, 3560), (f"{PREFIX}_2.ecg", 5.0, 3620),
            (f"{PREFIX}_3.ecg", 3.5, 3720)]
        expected = with_pauses(expected_ramp(368.2), [(3560, 20), (3600, 50), (3650, 35)])
        np.testing.assert_array_equal(record.leads[0].samples, expected)
        assert record.raw_metadata["end_written_at"] == datetime(2009, 9, 17, 8, 27, 30, 700000)

    def test_end_records_in_a_row_at_the_end(self, tmp_path: Path):
        chain = recorder_chain() + end_record(1951, (17, 9, 2009, 8, 54, 0, 0))
        record, other = parse(write_recording(tmp_path, chain=chain))
        assert other == []
        assert record.raw_metadata["end_written_at"] == datetime(2009, 9, 17, 8, 53, 49, 796000)
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))

    def test_resumed_without_end_record(self, tmp_path: Path):
        record, other = parse(resumed_without_end_record(tmp_path))
        assert other == [(f"Cardionics chain: {PREFIX}.chn has no End record after its last "
                          "chunk, the recording may be incomplete"), PAUSE_WARNING]
        assert record.raw_metadata["end_record"] is False
        assert record.raw_metadata["chunks"][-1]["end_s"] is None
        assert record.ecg_files[-1].end == START + timedelta(seconds=71.5 + 940)
        assert record.recording.duration == timedelta(seconds=53.5 + 958)

    @pytest.mark.parametrize("resumed", [
        (17, 9, 2009, 8, 21, 20, 0),     # before the End record
        (19, 9, 2009, 8, 21, 24, 0),     # two days later
        (0, 0, 0, 0, 0, 0, 0),           # not a date
    ], ids=["before", "too long", "no date"])
    def test_pause_of_unknown_length(self, tmp_path: Path, resumed: tuple):
        chain = false_start_chain(resumed=resumed)
        record, other = parse(write_recording(tmp_path, seconds=(18, 900, 100), chain=chain))
        assert other == [(f"Cardionics chain: the recording of {PREFIX}.chn stops before "
                          f"{PREFIX}_1.ecg and the write times of the chain do not tell for how "
                          "long, the samples follow without a gap")]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1018))
        pause, = record.raw_metadata["pauses"]
        assert (pause["before"], pause["seconds"], pause["samples"]) == (f"{PREFIX}_1.ecg", None, 0)
        assert record.ecg_files[1].start == START + timedelta(seconds=18)

    def test_chunk_that_resumes_cannot_be_read(self, tmp_path: Path):
        record, other = parse(gap_after_a_pause(tmp_path))
        assert other == [gap_warning(f"{PREFIX}_1.ecg", 900), PAUSE_WARNING]
        expected = with_pauses(expected_ramp(1018), [(180, 535)])
        expected[715:9715] = np.nan
        np.testing.assert_array_equal(record.leads[0].samples, expected)
        assert [f.error for f in record.ecg_files] == ["", BAD_MAGIC, ""]

    def test_start_when_the_first_chunk_cannot_be_read(self, tmp_path: Path):
        record, other = parse(false_start_that_cannot_be_read(tmp_path))
        assert other == [gap_warning(f"{PREFIX}.ecg", 18), PAUSE_WARNING,
                         start_warning(f"{PREFIX}_1.ecg")]
        assert record.recording.date == START
        assert record.ecg_files[1].start == START + timedelta(seconds=71.5)

    def test_start_from_chunk_headers_with_their_own_start(self, tmp_path: Path):
        path = false_start_chunk_starts(tmp_path)
        overwrite_start(tmp_path / f"{PREFIX}.ecg", size=600)
        record, other = parse(path)
        assert start_warning(f"{PREFIX}_1.ecg", record.recording.date) in other
        # The headers store whole seconds
        assert abs((record.recording.date - START).total_seconds()) <= 1

    def test_start_from_one_header_and_the_write_times(self, tmp_path: Path):
        chain = false_start_chain()[:2 * 276] + end_record(918, (17, 9, 2009, 8, 37, 17, 500))
        path = write_recording(tmp_path, seconds=(18, 900), chain=chain)
        (tmp_path / f"{PREFIX}_1.ecg").write_bytes(
            ishne_chunk(180, 9000, START + timedelta(seconds=71.5)))
        overwrite_start(tmp_path / f"{PREFIX}.ecg", size=600)
        record, other = parse(path)
        assert start_warning(f"{PREFIX}_1.ecg", record.recording.date) in other
        assert abs((record.recording.date - START).total_seconds()) <= 1

    @pytest.mark.parametrize("extra, fault", [
        (chain_record(900, 1951, (17, 9, 2009, 9, 0, 0, 0), "notes.txt"),
         "'notes.txt' is not an ISHNE .ecg file"),
        (bytes(276), "'' is not an ISHNE .ecg file"),
        (chain_record(900, 1900, (17, 9, 2009, 9, 0, 0, 0), f"{PREFIX}_3.ecg"),
         f"{PREFIX}_3.ecg is at 1900 s, the recording stopped at 1951 s"),
        (chain_record(900, 1951, (17, 9, 2009, 9, 0, 0, 0), f"{PREFIX}_3.ecg")
         + end_record(1900, (17, 9, 2009, 9, 1, 0, 0)),
         "End is at 1900 s, after 1951 s"),
    ], ids=["not a chunk", "empty record", "another time", "times go back"])
    def test_records_that_do_not_continue_the_recording(self, tmp_path: Path, extra, fault):
        record, other = parse(write_recording(tmp_path, chain=recorder_chain() + extra))
        assert other == [(f"Cardionics chain: {len(extra) // 276} record(s) after the End record "
                          f"of {PREFIX}.chn do not continue the recording ({fault}), ignored")]
        np.testing.assert_array_equal(record.leads[0].samples, expected_ramp(1951))
        assert record.raw_metadata["pauses"] == []

    def test_chunk_listed_before_and_after_a_stop(self, tmp_path: Path):
        chain = recorder_chain() + chain_record(900, 1951, (17, 9, 2009, 9, 0, 0, 0),
                                                f"{PREFIX}_1.ecg")
        with pytest.raises(CorruptedFileError, match="lists a chunk twice"):
            parse(write_recording(tmp_path, chain=chain))

    def test_chunk_missing_after_a_stop(self, tmp_path: Path):
        path = false_start(tmp_path)
        (tmp_path / f"{PREFIX}_2.ecg").unlink()
        record, other = parse(path)
        assert other == [gap_warning(f"{PREFIX}_2.ecg", 100, MISSING), PAUSE_WARNING]
        assert record.recording.duration == timedelta(seconds=1071.5)

    def test_file_parser(self, tmp_path: Path):
        path = false_start(tmp_path)
        with pytest.warns(UserWarning, match="stops and resumes 1 time"):
            record = FileParser.parse(path)
        assert record.source_format == "cardionics_chain"
        assert len(record.leads[0].samples) == 10715


READABLE = [
    recording, chunk_headers_with_their_own_start, lengths_within_one_second, no_end_record,
    stopped_within_its_first_second, chunk_with_an_odd_byte, late_chunk,
    files_with_another_separator, gap_in_the_middle, gap_at_the_start,
    gap_at_the_start_chunk_starts, gap_at_the_start_one_chunk_left,
    gap_at_the_start_and_no_start_time, gap_at_the_end, gap_at_the_end_without_end_record,
    damaged_header, missing_chunk, missing_first_chunk, missing_last_chunk_without_end_record,
    false_start, false_start_chunk_starts, stopped_as_a_chunk_starts, stops_in_a_row,
    resumed_without_end_record, pause_of_unknown_length, gap_after_a_pause,
    false_start_that_cannot_be_read,
]
REJECTED = [
    every_chunk_missing, missing_chunk_longer_than_a_chunk, short_chunk, total_over_one_second, other_patient, other_sampling_rate,
    no_chunk_can_be_read, gap_longer_than_a_chunk, gap_and_short_chunk,
]


class TestWithoutSamples:
    """read_samples=False: the header of each chunk is read, not its samples."""

    def test_samples_are_read_by_default(self):
        assert CardionicsChainParser().read_samples is True

    @pytest.mark.parametrize("recording", READABLE, ids=lambda f: f.__name__)
    def test_record_and_warnings_are_the_same_without_the_samples(self, tmp_path: Path, recording):
        path = recording(tmp_path)
        full, expected = parse(path)
        header, other = parse_header(path)
        assert other == expected
        assert without_samples(header) == without_samples(full)
        assert header.recording.duration == full.recording.duration
        assert [dataclasses.replace(lead, samples=None) for lead in header.leads] == [
            dataclasses.replace(lead, samples=None) for lead in full.leads]
        for lead in header.leads:
            assert lead.samples.dtype == np.float64
            assert lead.samples.shape == (0,)
        # The lengths are those of the samples the full parse joins
        paused = sum(pause["samples"] for pause in header.raw_metadata["pauses"])
        assert sum(f.samples for f in header.ecg_files) + paused == len(full.leads[0].samples)

    @pytest.mark.parametrize("recording", REJECTED, ids=lambda f: f.__name__)
    def test_errors_are_the_same_without_the_samples(self, tmp_path: Path, recording):
        path = recording(tmp_path)
        with pytest.raises(CorruptedFileError) as full:
            parse(path)
        with pytest.raises(CorruptedFileError) as header:
            parse_header(path)
        assert str(header.value) == str(full.value)

    def test_samples_are_not_read(self, tmp_path: Path, monkeypatch):
        path = write_recording(tmp_path)

        def fail(*args, **kwargs):
            raise AssertionError("the samples were read")

        monkeypatch.setattr(ishne_holter.ISHNEHolterParser, "_read_signal", fail)
        monkeypatch.setattr(np, "memmap", fail)
        record, other = parse_header(path)
        assert other == []
        assert [f.samples for f in record.ecg_files] == [9000, 9000, 1510]
        assert record.recording.duration == timedelta(seconds=1951)

    def test_patient_and_start_when_the_first_chunk_cannot_be_read(self, tmp_path: Path):
        record, other = parse_header(gap_at_the_start(tmp_path))
        assert other == [gap_warning(f"{PREFIX}.ecg", 900), start_warning(f"{PREFIX}_1.ecg")]
        assert record.patient.patient_id == "P0001"
        assert record.recording.date == START
        assert record.raw_metadata["start_inferred_from"] == f"{PREFIX}_1.ecg"
        first = record.ecg_files[0]
        assert (first.start, first.end, first.samples, first.error) == (
            START, START + timedelta(seconds=900), 9000, BAD_MAGIC)

    def test_chunk_headers_are_read_without_the_samples(self, tmp_path: Path, monkeypatch):
        path = write_recording(tmp_path)
        options = []
        init = ishne_holter.ISHNEHolterParser.__init__

        def recorded(self, read_samples=True):
            options.append(read_samples)
            init(self, read_samples)

        monkeypatch.setattr(ishne_holter.ISHNEHolterParser, "__init__", recorded)
        parse_header(path)
        parse(path)
        assert options == [False] * 3 + [True] * 3

    def test_file_parser_still_reads_the_samples(self, tmp_path: Path):
        record = FileParser.parse(write_recording(tmp_path))
        assert len(record.leads[0].samples) == 19510


class TestDetection:
    def test_detects_chain(self, tmp_path: Path):
        path = write_recording(tmp_path)
        assert CardionicsChainParser.can_parse(path, path.read_bytes()[:4096]) is True

    def test_detects_chain_holding_only_end(self, tmp_path: Path):
        path = tmp_path / "x.chn"
        path.write_bytes(END_RECORD)
        assert CardionicsChainParser.can_parse(path, END_RECORD) is True

    def test_rejects_other_extension(self, tmp_path: Path):
        path = tmp_path / "x.dat"
        path.write_bytes(recorder_chain())
        assert CardionicsChainParser.can_parse(path, recorder_chain()) is False

    def test_rejects_invalid_date(self, tmp_path: Path):
        data = chain_record(900, 900, (0, 13, 2009, 25, 0, 0, 0), "rec_1.ecg")
        path = tmp_path / "x.chn"
        path.write_bytes(data)
        assert CardionicsChainParser.can_parse(path, data) is False

    def test_rejects_short_file(self, tmp_path: Path):
        path = tmp_path / "x.chn"
        path.write_bytes(END_RECORD[:100])
        assert CardionicsChainParser.can_parse(path, END_RECORD[:100]) is False

    def test_rejects_ishne_file(self, tmp_path: Path):
        data = create_ishne_binary()
        path = tmp_path / "x.chn"
        path.write_bytes(data)
        assert CardionicsChainParser.can_parse(path, data[:4096]) is False
