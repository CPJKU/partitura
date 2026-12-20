from io import BytesIO
import unittest

from lxml import etree

from partitura import load_musicxml, save_mei, save_musicxml
from partitura.score import Beam


def note(step, beams, staff=1, voice=1, grace=False, short=False):
    markers = "".join(
        f'<beam number="{number}">{value}</beam>'
        for number, value in enumerate(beams, 1)
    )
    duration, kind = (1, "32nd") if short else (2, "16th")
    return (
        "<note>"
        + ("<grace/>" if grace else "")
        + f"<pitch><step>{step}</step><octave>4</octave></pitch>"
        + ("" if grace else f"<duration>{duration}</duration>")
        + f"<voice>{voice}</voice><type>{kind}</type><staff>{staff}</staff>"
        + markers
        + "</note>"
    )


def load(notes):
    xml = f"""<score-partwise version="4.0">
    <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
    <part id="P1"><measure number="1"><attributes>
    <divisions>8</divisions><time><beats>1</beats><beat-type>4</beat-type></time><staves>2</staves>
    </attributes>{notes}</measure></part></score-partwise>"""
    return load_musicxml(BytesIO(xml.encode()))


class TestMusicXMLBeams(unittest.TestCase):
    def test_cross_staff_beams_and_hooks(self):
        markers = [
            ("begin", "forward hook"),
            ("continue", "begin"),
            ("continue", "end"),
            ("end", "backward hook"),
        ]
        score = load(
            "".join(
                note(step, values, staff)
                for step, values, staff in zip("CDEF", markers, [1, 2, 2, 1])
            )
        )
        for _ in range(2):
            notes = score[0].notes
            assert notes[0].beam.notes == notes
            assert [n.staff for n in notes] == [1, 2, 2, 1]
            xml = save_musicxml(score)
            elements = etree.fromstring(xml).findall(".//note")
            assert [tuple(b.text for b in n.findall("beam")) for n in elements] == markers
            assert [b.level for b in notes[1].beams] == [1, 2]
            assert notes[1].beams[1].notes == notes[1:3]
            score = load_musicxml(BytesIO(xml))

    def test_grace_beam(self):
        score = load(
            note("C", ["begin"], grace=True)
            + note("D", ["end"], grace=True)
            + note("E", [])
        )
        assert etree.fromstring(save_musicxml(score)).xpath("//beam/text()") == [
            "begin",
            "end",
        ]

    def test_separate_voices(self):
        score = load(
            note("C", ["begin"])
            + '<backup><duration>2</duration></backup>'
            + note("E", ["begin"], voice=2)
            + note("F", ["end"], voice=2)
            + '<backup><duration>2</duration></backup>'
            + note("D", ["end"])
        )
        beams = list(score[0].iter_all(Beam))
        assert sorted([n.step for n in b.notes] for b in beams) == [["C", "D"], ["E", "F"]]

    def test_three_levels_and_default_number(self):
        score = load(
            note("G", ["begin"]).replace(' number="1"', "")
            + note("F", ["continue", "begin", "begin"], short=True)
            + note("E", ["end", "end", "end"], short=True)
        )
        xml = etree.fromstring(save_musicxml(score))
        assert xml.xpath("//note[2]/beam/@number") == ["1", "2", "3"]
        assert xml.xpath("//note[2]/beam/text()") == ["continue", "begin", "begin"]

    def test_voice_mismatch(self):
        with self.assertWarnsRegex(UserWarning, "without begin"):
            score = load(note("C", ["begin"]) + note("D", ["end"], voice=2))
        assert not list(score[0].iter_all(Beam))

        score = load(note("C", ["begin"]) + note("D", ["end"]))
        score[0].notes[-1].voice = 2
        with self.assertWarnsRegex(UserWarning, "invalid beam"):
            xml = save_musicxml(score)
        assert not etree.fromstring(xml).findall(".//beam")

    def test_mei_groups_primary_beam_only(self):
        for separator, expected in [("", 1), ('</measure><measure number="2">', 0)]:
            score = load(
                note("C", ["begin", "begin"]) + separator + note("D", ["end", "end"])
            )
            for i, member in enumerate(score[0].notes):
                member.id = f"n{i}"
            xml = etree.fromstring(save_mei(score))
            self.assertEqual(len(xml.findall(".//{*}beam")), expected)
            xml = etree.fromstring(save_musicxml(score))
            self.assertEqual(len(xml.findall(".//beam")), 4)

    def test_edited_beam(self):
        for remove in (True, False):
            score = load(
                note("C", ["begin"])
                + note("D", ["continue", "begin"])
                + note("E", ["end", "end"])
            )
            first = score[0].notes[0]
            if remove:
                score[0].remove(first)
            else:
                first.assign_beam(None)
            with self.assertWarnsRegex(UserWarning, "invalid beam"):
                xml = etree.fromstring(save_musicxml(score))
            self.assertFalse(xml.findall(".//beam"))
            self.assertEqual(xml.xpath("//step/text()"), list("DE" if remove else "CDE"))
