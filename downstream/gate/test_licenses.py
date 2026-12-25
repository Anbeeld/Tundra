import unittest
from check_licenses import MAYA, TRACES, problems


class Gate(unittest.TestCase):
    def test_clean(self):
        for file in [MAYA + "LICENSE", MAYA + "NOTICE.md", "third_party/" "foo/LICENSE"]:
            self.assertFalse(list(problems("a.cu", "// SPDX-License-" "Identifier: MIT\n// " + file,
                                           {file})))
        self.assertFalse(list(problems("a.cpp", "third_party/" "foo/LICENSE", {"engine/third_party/" "foo/LICENSE"})))

    def test_missing(self):
        for ref in [MAYA + "NOTICE.md", "engine/third_party/" "foo/LICENSE", "third_party/" "../LICENSE"]:
            self.assertTrue(list(problems("README.md", ref, set())))

    def test_license(self):
        for header in ["Project Maya Attribution" + " License", "SPDX-License-" "Identifier: GPL-3.0",
                       "Licensed under the Apache" + " License", "SPDX-License-" "Identifier: MIT AND BSD"]:
            self.assertTrue(list(problems("new.cu", "// " + header, set())))

    def test_marker(self):
        for text in ["Co-Authored-" + "By: X", "via Голова", "Created with Perplexity", "Claude", "Codex", "Antigravity"]:
            self.assertTrue(TRACES.search(text))
            self.assertTrue(list(problems("downstream/legal/NOTICE.template", text, set())))
