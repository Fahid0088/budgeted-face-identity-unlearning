"""Offline saved-markup fixtures only; no external data acquired by these tests."""

import importlib.util

from face_unlearning.paths import CORE

spec = importlib.util.spec_from_file_location("acquire_celeba", CORE / "scripts/acquire_celeba.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_official_drive_display_type_is_not_part_of_filename():
    html = '<div data-id="file1" data-tooltip="img_align_celeba.zip Compressed archive"><strong>img_align_celeba.zip</strong></div>'
    assert module.entries(html) == [
        {"id": "file1", "name": "img_align_celeba.zip", "resourcekey": None}
    ]


def test_resource_keys_are_read_from_official_listing_not_guessed():
    html = '<div data-id="folder1" data-tooltip="Img Shared folder"><strong>Img</strong></div>[[null,"folder1"],null,"0-examplekey"]'
    assert module.entries(html) == [{"id": "folder1", "name": "Img", "resourcekey": "0-examplekey"}]
