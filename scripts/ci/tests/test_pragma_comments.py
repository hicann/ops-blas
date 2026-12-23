# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import subprocess
import tempfile
import unittest
from pathlib import Path


CHECK = Path(__file__).resolve().parents[1] / "check_pragma_once.sh"


class PragmaCommentsTest(unittest.TestCase):
    def test_directives_and_comments(self):
        cases = (
            ("/*\n#pragma once\n*/", 1),
            ("// #pragma once", 1),
            ("#pragma once_more", 1),
            ("int size = 1'000; /* '\n#pragma once\n*/", 1),
            ("""char q = '"'; /* "\n#pragma once\n*/""", 1),
            ("""char q = '"'; /* "\n*/ #pragma once""", 0),
            (r"""char q = '\''; char c = '"'; /* " note""" + "\n#pragma once\n*/", 1),
            ('const char *s = "/*";\n#pragma once', 0),
            ("/* note */ #pragma once", 0),
            ("#pragma /* note */ once", 0),
            ("// /*\n# pragma once// note", 0),
            ("#pragma once/* note */", 0),
            ("#pragma once\r\n", 0),
        )
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "example.hpp"
            for text, status in cases:
                with self.subTest(text=text):
                    header.write_text(text + "\nstruct Item {};\n", encoding="utf-8")
                    result = subprocess.run(
                        [str(CHECK), "--files", str(header)],
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, status, result.stdout)


if __name__ == "__main__":
    unittest.main()
