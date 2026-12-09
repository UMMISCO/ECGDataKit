# Supported Formats

ECGDataKit parses 14 ECG file formats via content-based detection, not file extensions. Parsers with a reliable magic number are tried first and loose sniffers last (`Parser.PRIORITY`).

| Format | File Types | Parser Class | Detection |
|--------|-----------|--------------|-----------|
| HL7 aECG | `.xml` | `HL7aECGParser` | `<AnnotatedECG` in header |
| Philips Sierra XML | `.xml` | `SierraXMLParser` | `<restingecgdata` in header |
| GE MUSE XML | `.xml` | `GEMuseXMLParser` | `<RestingECG>` in header |
| ISHNE Holter | `.ecg` | `ISHNEHolterParser` | `ISHNE1.0` magic bytes |
| Mortara ELI (EL250/ELI280) | `.xml` | `MortaraEL250Parser` | `<ECG` root + ELI elements or attributes |
| EDF / EDF+ | `.edf` | `EDFParser` | `"0       "` at offset 0 + valid structure |
| SCP-ECG | `.scp` | `SCPECGParser` | Section 0 header at offset 6 (ID at byte 8) and a valid pointer table |
| DICOM Waveform | `.dcm` | `DICOMWaveformParser` | `DICM` at offset 128 |
| WFDB (PhysioNet) | `.hea` + `.dat` | `WFDBParser` | valid `.hea` header, or a `.dat` with a sibling `.hea` |
| MFER | `.mwf`, `.mfer`, `.mfr` | `MFERParser` | `MFR ` preamble or a chain of known MFER tags |
| EDAN ARC Holter (experimental) | recording folder, `patient.hea` + `ecgraw.dat`, `.arc` | `EDANARCHolterParser` | `patient.hea` with sibling `ecgraw.dat`, or an `.arc` with a known signature |
| AliveCor Kardia JSON | `.json` | `AliveCorKardiaParser` | JSON object with Kardia recording keys (`recordedAt`, `algorithmDetermination`, ...) |
| XLE ECG (experimental) | `.xle` | `XLEParser` | `.xle` file with a 256 KiB header holding the patient field labels, and whole 16-byte frames after it |
| Cardionics Holter chain | `.chn` + `.ecg` | `CardionicsChainParser` | `.chn` file whose first record holds a valid date and an `.ecg` file name or `End` |

## HL7 aECG

The HL7 annotated ECG standard (**ANSI/HL7 V3 aECG**) is an XML-based format widely used for regulatory ECG submissions to the FDA. Files contain waveform data, patient demographics, annotations, and measurements in a structured XML hierarchy.

**Dependencies:** No optional dependency (XML is read with the core dependency `defusedxml`).

ECGDataKit also writes this format: a record read from any supported format can be exported as HL7 aECG (see {doc}`../api/export`).

## Philips Sierra XML

The proprietary XML format produced by Philips/Sierra ECG management systems. Found on devices like the PageWriter TC series and IntelliSpace ECG. Contains lead data, patient info, and interpretation statements.

**Dependencies:** No optional dependency (XML is read with the core dependencies `defusedxml` and `xmltodict`).

## GE MUSE XML

XML export format from GE Healthcare's MUSE ECG management system. Contains base64-encoded waveform data, patient demographics, measurements, and interpretation text. Common in hospital GE environments.

**Dependencies:** No optional dependency (XML is read with the core dependency `defusedxml`).

## ISHNE Holter

A binary format defined by the International Society for Holter and Noninvasive Electrocardiology. Designed for long-duration Holter recordings. Contains a fixed-length header with patient info and signal metadata, followed by raw sample data.

**Dependencies:** None (the CRC-16 check uses the standard library). Some recorders store a constant instead of a real checksum: the mismatch is reported as `ChecksumWarning` and `raw_metadata["checksum_valid"]`.

The number of samples is taken from the file size: some writers store a nominal or wrong count in the header (both are kept in `raw_metadata`). Leads whose code is 0 (unknown) or 1 (generic bipolar) have no name in the file and are named `Lead 1`, `Lead 2`...

**Without the samples.** `ISHNEHolterParser(read_samples=False).parse(path)` reads the header and the comments only. The record is the same except for the samples: each lead has its settings and an empty `samples` array. `recording.duration` and `raw_metadata["samples_per_lead"]` still give the length of the recording, from the file size. `raw_metadata["lead_fault_samples"]` is `None`, since counting them needs the samples. `FileParser.parse` always reads the samples.

**Beat annotations.** A Holter often comes with a beat annotation file of the same name, `.ann`, in the layout the THEW defines ([ECG Annotations file](http://thew-project.org/papers/ishneAnn.pdf)): the ISHNE header of the recording with the magic `ANN  1.0`, the position of the first annotation, then one 4-byte record per beat (label, second label, samples since the previous beat). {func}`~ecgdatakit.read_ishne_annotations` reads it into a {class}`~ecgdatakit.models.BeatAnnotations`: positions in samples of the recording, labels (`N` normal, `V` ventricular, `S` supraventricular, `X` artefact, `U` unknown...) and second labels. A `!` record (timeout) only extends an interval longer than 65535 samples and is not returned as a beat.

```python
from ecgdatakit import FileParser, read_ishne_annotations

record = FileParser.parse("TDP1_001.ecg")
beats = read_ishne_annotations("TDP1_001.ann")
beats.counts()      # {'N': 65063, 'V': 536, 'S': 404}
beats.times[:3]     # seconds from the start of the recording
```

## Cardionics Holter chain

Cardionics Holter recorders split a recording into ISHNE Holter files of a fixed length (usually 15 minutes), called chunks below. The first chunk has the name of the `.chn` file with the `.ecg` extension (`rec.ecg` for `rec.chn`). The next ones are numbered (`rec_1.ecg`, `rec_2.ecg`...) and listed in the `.chn` file. Parsing the `.chn` file gives the whole recording. Each chunk can still be parsed on its own as an ISHNE Holter file.

What the parser reads:

- **Chain.** One 276-byte record per numbered chunk, in recording order: the nominal chunk length, the time from the start of the recording to the start of the chunk, the time the record was written, and the file name of the chunk. A record named `End` is written when the recording stops, and holds the length recorded so far. It is the last record, unless the recording was resumed (see below).
- **Chunk times.** The first chunk runs from 0 to the start of the first listed chunk. Each listed chunk runs to the start of the next one, or to the `End` record that follows it. A chain holding only an `End` record at 0 s is a recording stopped within its first second.
- **Chunk of no length.** A recording stopped as a new chunk starts leaves a last chunk that starts at the time of `End`. It is read as any chunk, and holds less than a second of samples.
- **Signal.** Each chunk is read with `ISHNEHolterParser`, and the leads are joined in the order of the chain, not in the order of the file names. Patient, recording start, device and lead settings come from the first chunk, or from the first one that can be read (see below). The duration is that of all the samples.
- **Chunk files.** They are looked up in the folder of the `.chn` file, whatever their case. A folder stored in the chain is ignored.
- **Chunk files named with `-` for `_`.** A chunk that is not found is looked up with `-` for `_`, and `_` for `-`, in its name: `090917082106ABC-DE_1.ecg` for `090917082106ABC_DE_1.ecg`. The file is used if it is the only one of the folder with that name, otherwise the chunk is missing (see below). A `UserWarning` gives the number of chunks read that way. `record.ecg_files` and the `name` of `raw_metadata["chunks"]` keep the name of the chain, `filepath` gives the file used.

Checks:

- A chunk listed twice, a chunk of another patient, a chunk whose leads, sampling rate or scale differ from the first one that can be read, or chunk times that go back raise `CorruptedFileError`.
- The samples of each chunk must last as long as the chunk in the chain (its end minus its start), and the samples of all the chunks as long as the recording given by `End`, within 1 s since the chain stores whole seconds. Otherwise the leads would not match the chain times, and `CorruptedFileError` is raised with the chunks that differ.
- A chunk whose header start time is neither the start of the recording nor the end of the previous chunks issues a `UserWarning`.
- A chain that does not end with an `End` record issues a `UserWarning`. The last chunk and the total length are then not checked.
- Warnings and errors raised while reading a chunk name the chunk.

Chunks that cannot be read, or are missing:

- **Gap.** A chunk file that is not a valid ISHNE file (for example, its header was overwritten on a damaged disk) is a gap. So is a chunk whose file is missing: not found under its name, in another case, or with `-` for `_`. Its samples are NaN in every lead, for the time the chain gives it, so the next samples keep their time and nothing is joined across the gap. A `UserWarning` names the chunk and the reason.
- **Where the gap is.** The entry of the chunk in `record.ecg_files` has `error` set, with its `start`, `end` and number of samples. `error` is `file is missing` for a missing chunk, the decoding error otherwise. Filtering and resampling refuse NaN samples, so leave the gaps out first.
- **Start of the recording.** If the first chunk cannot be read, `record.recording.date` is taken from the headers of the other chunks, with a `UserWarning`. A header holds the start of the recording or the start of its chunk. Two headers that agree tell which. With one header, the write times of the chain decide, and the start must be within one minute of them. If the start cannot be found, `record.recording.date` is `None`.
- **Last chunk of a chain without `End`.** Its length is unknown, so it is left out of the leads, with a warning. Its `end` is `None`.
- **Damaged header.** A chunk whose header can be read, but has a wrong checksum and differs from the other chunks (patient, leads, sampling rate or scale), is a gap too. This applies only when another chunk has a right checksum, which then gives the patient and the lead settings.
- **Gap length.** A gap longer than the chunk length of the chain raises `CorruptedFileError`: the chain times are then wrong.
- **Other chunks.** They are checked as usual.
- If no chunk can be read, `CorruptedFileError` is raised. This includes a chain whose chunks are all missing.

Recordings stopped and resumed:

- **Stop.** The recorder can stop a recording and resume it in the same chain. The `End` record of the stop is then followed by the record of the next chunk, which starts at the time of that `End` record, and the chain ends with another `End` record. All the chunks are read. Several stops are read the same way.
- **Pause.** The times of the chain count recorded time, not the time the recording is stopped. That time is known from the write times of the records: from the writing of the `End` record to the writing of the record of the chunk that resumes. It is filled with NaN in every lead, so the samples after it keep their time. A `UserWarning` gives the number of stops and the time stopped.
- **Where the pauses are.** A pause belongs to no chunk: in `record.ecg_files`, the chunk that resumes starts after the end of the previous one. `raw_metadata["pauses"]` lists the pauses (see below), and is empty for a recording that was not stopped. `record.recording.duration` counts the pauses.
- **Pause of unknown length.** If a write time is missing, if the chunk that resumes was written before the `End` record, or more than 24 hours after it, the pause is not known. It is left out with a `UserWarning`, and the samples follow without a gap. Its `seconds` is `None` in `raw_metadata["pauses"]`.
- **Records that do not continue the recording.** Records after an `End` record are ignored, with a `UserWarning` that gives the reason, when they are not a resumption: a record that is not an ISHNE file, a chunk that does not start at the time of the `End` record, or times that go back.

To find the short runs of a recording that was stopped, such as a false start before the real recording:

```python
runs, length = [], 0
resumes = {pause["before"] for pause in record.raw_metadata["pauses"]}
for f in record.ecg_files:
    if f.name in resumes:
        runs.append(length)
        length = 0
    length += f.samples
runs.append(length)
seconds = [n / record.leads[0].sampling_rate for n in runs]
```

To know if a recording has gaps:

```python
gaps = [f for f in record.ecg_files if f.error]
for f in gaps:
    print(f.name, f.start, f.end, f.error)
```

To take only the signal that was read, chunk by chunk:

```python
lead = record.leads[0]
for chunk in record.raw_metadata["chunks"]:
    if chunk["error"] is None:
        first = chunk["first_sample"]
        samples = lead.samples[first: first + chunk["samples"]]
```

`record.ecg_files` lists the chunks in order, as {class}`~ecgdatakit.models.ECGFile` entries: file name, start and end in the recording (from the chain times, or from the samples for the last chunk of a chain without `End`), number of samples, and `error`. `error` is empty for a chunk that was read. Otherwise it gives the reason, and `samples` is the length of the gap. The first chunk starts at `record.recording.date`.

`raw_metadata["chunks"]` gives more detail on each chunk. Each entry gives the chunk file (`name`, `filepath`), the index of its first sample in the joined leads (`first_sample`), its number of samples (`samples`), why it could not be read (`error`, `None` for a chunk that was read), its start time from its ISHNE header (`start`), its times in the chain (`start_s`, `end_s`, in seconds of recorded time, which do not count the pauses), the values of its chain record (`nominal_s`, `written_at`), `listed` (`False` for the first chunk, which has no record, so its `nominal_s` and `written_at` are `None`), its own annotations (`annotations`) and its own `raw_metadata` (`ishne`). For a chunk that could not be read, `start` is `None`, and `annotations` and `ishne` are empty. For a missing chunk, `filepath` is `None` too. `raw_metadata["end_record"]`, `raw_metadata["end_elapsed_s"]` and `raw_metadata["end_written_at"]` describe the `End` record that ends the chain. `raw_metadata["pauses"]` has one entry per stop that was resumed: the chunk that resumes (`before`), the recorded time at the stop (`elapsed_s`), the length of the pause (`seconds`, `None` if it is not known), the index of its first sample in the joined leads and its number of samples (`first_sample`, `samples`), and the write times it is taken from (`stopped_at`, `resumed_at`). `raw_metadata["start_inferred_from"]` names the chunk that gave the start of the recording if the first chunk could not be read, and is `None` otherwise.

```python
from ecgdatakit import FileParser

record = FileParser.parse("recording.chn")
for f in record.ecg_files:
    print(f.name, f.start, f.end, f.samples, f.error or "read")
```

Without the samples:

`CardionicsChainParser(read_samples=False)` reads the header of each chunk and not its samples, which takes a small part of the time. Use it to list recordings: patient, start, duration, chunks and gaps.

- **Same checks.** The number of samples of a chunk comes from the size of its file, as when the samples are read. The chain is checked the same way, with the same warnings and errors. A chunk that cannot be read is a gap, and the patient and the start of the recording come from the other chunks.
- **Same record, without the samples.** Each lead has its settings and an empty `samples` array. `record.recording.duration`, `record.ecg_files` and `raw_metadata["chunks"]` are those of the full recording. In `raw_metadata["chunks"]`, `ishne["lead_fault_samples"]` is `None`, since counting them needs the samples.
- **Called directly.** `FileParser.parse` always reads the samples, so the parser is called directly. As for any parser called directly, `record.file_format.name` and `record.file_format.parser` are not set.

```python
from ecgdatakit.parsing.parsers.cardionics_chain import CardionicsChainParser

record = CardionicsChainParser(read_samples=False).parse("recording.chn")
print(record.patient.patient_id, record.recording.date, record.recording.duration)
for f in record.ecg_files:
    print(f.name, f.start, f.end, f.samples, f.error or "read")
```

**Dependencies:** None.

## Mortara ELI (EL250/ELI280)

XML format produced by Mortara/Welch Allyn ELI series ECG devices (ELI 250, ELI 280). Stores multi-channel waveform data with per-channel metadata in a straightforward XML structure.

**Dependencies:** No optional dependency (XML is read with the core dependency `defusedxml`).

## EDF / EDF+

The **European Data Format** is an open standard for multi-channel biosignal data exchange. EDF+ extends the original EDF with annotations and discontinuous recordings. Used across polysomnography, EEG, and ECG.

**Dependencies:** None (pure binary parsing).

## SCP-ECG

The **Standard Communications Protocol for computer-assisted Electrocardiography** (EN 1064 / ISO 11073-91064). A compact binary format with section-based structure storing patient data, Huffman-compressed waveforms, measurements, and interpretation. Supports both reference-beat and full-disclosure storage.

**Dependencies:** None.

## DICOM Waveform

DICOM (Digital Imaging and Communications in Medicine) can store ECG waveforms in the Waveform Information Object Definition. Contains structured patient, study, and series data alongside encoded signal channels.

**Dependencies:** Requires `pydicom` for DICOM file reading.

```bash
pip install "ecgdatakit[dicom]"
```

## WFDB (PhysioNet)

The format used by **PhysioNet** and the WFDB (WaveForm DataBase) toolset. Consists of a header file (`.hea`) describing the signal layout and one or more binary data files (`.dat`) containing raw samples. Commonly used in research datasets like MIT-BIH, PTB-XL, and MIMIC.

**Dependencies:** None. Requires both `.hea` and `.dat` files in the same directory. FLAC storage formats 508/516/524 (used by MIMIC-IV waveforms) are not supported and raise `UnsupportedFormatError`. When a signal gives no unit, the WFDB default mV is used and flagged with a warning.

## MFER

The **Medical waveform Format Encoding Rules** (ISO 22077) is a lightweight binary format popular in Japan and Asia. Uses a tag-length-value (BER) encoding with compact representation. Supports multiple channels and various data types. Only the first frame's channel layout is joined into leads: later frames that redefine channels, sampling or scaling are reported in `raw_metadata["frames"]` with a warning.

**Dependencies:** None.

## EDAN ARC Holter (experimental)

```{warning}
EDAN support is experimental. EDAN does not publish this format: the parser follows a partial reverse-engineered description and has not been checked on a wide range of recorders. Every parse issues a `UserWarning`. Check sample values and metadata against the recorder's own export before using the data.
```

Holter recordings from EDAN devices, either as a recording folder (`patient.hea` with a sibling `ecgraw.dat`) or as a single `.arc` archive. The format is not publicly documented and the file does not state the count to voltage factor, so samples stay in raw counts (`is_raw=True`, no unit). "NEUTRAL" `.arc` archives are reverse engineered (`raw_metadata["reverse_engineered"]` is `True`) and their 250 Hz rate is not read from the file (`raw_metadata["sampling_rate_stated"]` is `False`).

**Dependencies:** None.

## AliveCor Kardia JSON

ECG recordings from KardiaMobile (single lead) and KardiaMobile 6L devices, as returned by the [Kardia API](https://developers.kardia.com) (`GET /v1/recordings/:id`). The file holds the signal twice: `raw` goes to `record.leads` and `enhanced` (filtered by AliveCor) to `record.leads_enhanced`. Samples are scaled with `amplitudeResolution` (nanovolts per count). `algorithmDetermination` is the device's automatic analysis (`interpretation.source` is `"machine"`). Kardia 12L recordings use another layout and raise `UnsupportedFormatError`.

**Dependencies:** None.

## XLE ECG (experimental)

```{warning}
XLE support is experimental. The manufacturer gives no public description of this format. The layout, the sampling rates, the lead order and the voltage scales were worked out from sample files and a third-party reader of the format. They are not validated by the manufacturer's documentation. `UserWarning`s say so: one at every parse for the format, one when the file holds a representative beat, and one for the voltage scale each time the samples are converted to physical units.
```

8-channel ECG recordings in `.xle` files: a 256 KiB header, then the signal up to the end of the file. What the parser reads:

- **Signal.** 8 channels of signed 16-bit samples. Only the low 16 bits of each value are stored, so a baseline that drifts past the 16-bit range wraps around. The parser undoes these wraps to give a continuous signal (`raw_metadata["wraps_undone"]` counts them).
- **Leads.** I, II, then the six chest leads. The chest leads are stored against the right arm, not against Wilson's central terminal, so they are named `CR1` to `CR6`. Leads III, aVR, aVL and aVF are not stored. They are computed only on request (see below).
- **Patient fields.** Given name, family name, ID, sex and history go to `record.patient`. The birth date is free text in the file, kept as stored in `raw_metadata["birth_date_text"]` and not converted to a date. The comment goes to `raw_metadata["comment"]`.
- **Recording date and time.** They go to `record.recording.date`. Dates with dots are read day first (`27.04.99`), dates with slashes month first (`04/27/99`). The text is kept in `raw_metadata["recording_date_text"]` and `raw_metadata["recording_time_text"]`.
- **Representative beat.** The header holds the averaged beat of the recording on the 8 channels, 1 s long. It is stored as the sum of the averaged beats, sample-to-sample changes only. The parser adds the changes up and divides them by the number of beats averaged, which is also stored. The beat goes to `record.representative_beats`, in the same lead order and with the same names as the leads. Each sample of the stored beat also comes with a count whose meaning is not confirmed. It starts at the number of beats averaged, and on the sample files it falls to 0 or below where the beat data ends. The beat ends at the first sample where it does. The QRS onset and offset of the beat go to `record.annotations` (`representative_beat_qrs_onset_ms`, `representative_beat_qrs_offset_ms`), with the number of beats averaged (`representative_beat_beats_averaged`). The number of QRS complexes detected goes to `record.measurements.qrs_count`.

What the file does not store, and where the parser takes it from:

- **The voltage scale.** It is set to 0.9375 µV per count, the scale of the third-party reader. With `auto_scale=True` (the default) the samples are converted to mV with it, and the conversion issues the scale warning. With `auto_scale=False` the samples stay in counts and this warning comes with `record.to_physical()`. Treat the converted amplitudes as experimental. `raw_metadata["resolution_stated"]` is `False`.
- **The sampling rate.** It is set to 1000 Hz, the rate that matches the sample files (heart cycle intervals, mains interference at 50 Hz), and `raw_metadata["sampling_rate_stated"]` is `False`.
- **The lead order.** It matches the waveforms of the sample files and the third-party reader. `raw_metadata["lead_order_stated"]` is `False`.
- **The sampling rate of the representative beat.** It is set to 5000 Hz: the file stores the QRS bounds both in ms and in beat samples, and the second are always 5 times the first. Its lead order is taken to be the one of the leads. `raw_metadata["representative_beat_sampling_rate_stated"]` and `raw_metadata["representative_beat_lead_order_stated"]` are `False`.
- **The voltage scale of the representative beat.** It is set to the scale of the leads divided by 1.6, so 0.9375 / 1.6 = 0.5859375 µV per count. The beat is converted to mV with the leads, and the scale warning says so. `raw_metadata["representative_beat_scale_stated"]` is `False` and `raw_metadata["representative_beat_scale_factor"]` is `1.6`. See below for how the factor was found.

**How the scale of the representative beat was found.** The file stores no scale for the beat, and the beat is larger than the leads in counts. On each sample file, the median beat of the leads was taken around every QRS complex of the recording. The representative beat was brought to 1000 Hz by averaging groups of 5 samples, and aligned with it. Where the two have the same shape on every lead (correlation of at least 0.99, 9 files), the beat is 1.66 ± 0.06 times the median beat of the leads in peak-to-peak amplitude, and 1.65 ± 0.06 with a fit over the whole beat. An independent estimate over 44 files gave 1.595 ± 0.014. The parser uses 1.6. It is exactly 8/5, the ratio expected if each 1000 Hz sample of the leads were the sum of five 5000 Hz samples divided by 8. This explanation is not confirmed by any documentation. Treat the amplitudes of the beat as experimental, like those of the leads.

**Wilson correction (optional).** `XLEParser(wilson_correction=True)` refers the chest leads to Wilson's central terminal, `V = CR - (I + II) / 3`, and names them `V1` to `V6`. It also issues a `UserWarning`, since the correction is experimental too. The representative beat gets the same correction.

**Missing leads (optional).** `XLEParser(wilson_correction=True, compute_missing_leads=True)` also adds III, aVR, aVL and aVF, computed from I and II with the Einthoven and Goldberger formulas: `III = II - I`, `aVR = -(I + II) / 2`, `aVL = I - II / 2`, `aVF = II - I / 2`. A `UserWarning` says they were computed, and `raw_metadata["computed_leads"]` lists them. `compute_missing_leads` requires `wilson_correction=True` and raises `ValueError` without it. The representative beat gets the same leads.

With both options the leads and the representative beat hold the standard 12 leads, in the order I, II, III, aVR, aVL, aVF, V1 to V6. `FileParser` applies neither option. Call the parser directly, then convert:

```python
from ecgdatakit.parsing.parsers.xle import XLEParser

record = XLEParser(wilson_correction=True, compute_missing_leads=True).parse("recording.xle")
record = record.to_physical().convert_units("mV")
```

**Dependencies:** None.
