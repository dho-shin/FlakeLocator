"""Focused checks: coordinate accuracy, false positives, TIFF I/O, exports, UI drops."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import tifffile
from PIL import Image

from flake_locator import App, MatchResult, Session, annotated, estimate, file_signature, label_for, locate, open_pixels, save_session


class LocatorTests(unittest.TestCase):
    def test_weak_but_geometric_match_returns_candidate(self):
        points = np.float32([[50,50],[250,50],[450,50],[50,250],[450,250],[50,400],[250,400],[450,400]])
        qkeys = [cv2.KeyPoint(float(x), float(y), 5) for x,y in points]
        tkeys = [cv2.KeyPoint(float(x+150), float(y+100), 5) for x,y in points]
        descriptors = np.zeros((8,128), dtype=np.float32)
        matches = [[cv2.DMatch(i,i,1.0), cv2.DMatch(i,(i+1)%8,10.0)] for i in range(8)]
        matcher = SimpleNamespace(knnMatch=lambda *args, **kwargs: matches)
        query = np.zeros((500,600,3), dtype=np.uint8)
        target = np.zeros((1000,1400,3), dtype=np.uint8)
        with patch("flake_locator.cv2.FlannBasedMatcher", return_value=matcher):
            corners, count, _, _, _, reason = estimate(query, (qkeys, descriptors), target, (tkeys, descriptors))
        self.assertEqual(count, 8)
        self.assertTrue(reason)
        np.testing.assert_allclose(corners, [[150,100],[750,100],[750,600],[150,600]], atol=0.01)

    def test_labels(self):
        self.assertEqual(label_for(Path("261116Gr2-1_1x5.tif")), "261116Gr2-1_1")
        self.assertEqual(label_for(Path("261116Gr2-2_1_20261122_194412_52.tif")), "261116Gr2-2_1")

    def test_locate_export_and_reject_blank(self):
        rng = np.random.default_rng(42)
        pixels = np.full((1000, 1400, 3), (100, 90, 160), dtype=np.uint8)
        for _ in range(1000):
            center = tuple(int(x) for x in rng.integers([10, 10], [1390, 990]))
            color = tuple(int(x) for x in rng.integers(40, 240, 3))
            cv2.circle(pixels, center, int(rng.integers(2, 13)), color, -1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            map_path = root / "sample_map.tif"
            tifffile.imwrite(map_path, pixels, photometric="rgb")
            # Magnify and change brightness to exercise actual feature matching.
            photo = cv2.resize(pixels[300:650, 500:1000], None, fx=1.6, fy=1.6)
            photo = np.clip(photo.astype(float)*0.85+10, 0, 255).astype(np.uint8)
            photo_path = root / "sample_1x5.tif"
            tifffile.imwrite(photo_path, photo, photometric="rgb")
            blank = root / "blank.tif"
            tifffile.imwrite(blank, np.full_like(photo, 100), photometric="rgb")
            session = locate(map_path, [photo_path, blank], lambda _: None, search_side=1400)
            self.assertEqual([r.status for r in session.results], ["matched", "unmatched"])
            expected = np.array([[500, 300], [1000, 300], [1000, 650], [500, 650]])
            np.testing.assert_allclose(session.results[0].corners, expected, atol=3)
            output = save_session(session, root, 3000, crops=True, log=lambda _: None)
            self.assertEqual(output, root/"sample_map_marked.jpg")
            self.assertTrue(output.is_file())
            self.assertFalse(list(root.glob("*.json")))
            self.assertFalse(list(root.glob("*.csv")))
            self.assertEqual(len(list(root.glob("*detail.tif"))), 1)
            # Verify original pixels and exported detail are still readable.
            np.testing.assert_array_equal(tifffile.imread(map_path), pixels)
            self.assertEqual(tifffile.imread(next(root.glob("*detail.tif"))).dtype, np.uint8)
            marked = np.array(annotated(session, 3000))
            self.assertTrue(np.any((marked[:,:,0] > 200) & (marked[:,:,1] < 60) & (marked[:,:,2] < 60)))
            session.results[0].included = False
            with self.assertRaises(ValueError):
                save_session(session, root)

    def test_lzw_fallback_and_stack_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"space 한글 photo.tif"
            pixels = np.random.default_rng(7).integers(0, 255, (100, 130, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path, compression="tiff_lzw")
            with open_pixels(path) as actual:
                np.testing.assert_array_equal(actual, pixels)
            stack = Path(temp)/"stack.tif"
            tifffile.imwrite(stack, np.zeros((2, 100, 130), dtype=np.uint8), photometric="minisblack")
            with self.assertRaises(ValueError):
                with open_pixels(stack):
                    pass


class SaveTests(unittest.TestCase):
    def make_session(self, root):
        path = root / "sample_map.tif"
        pixels = np.full((100, 150, 3), 120, dtype=np.uint8)
        tifffile.imwrite(path, pixels, photometric="rgb")
        result = MatchResult(str(root/"photo.tif"), "sample_1", status="matched",
                             corners=[[20, 20], [80, 20], [80, 70], [20, 70]])
        return Session(path, 150, 100, Image.fromarray(pixels), [result], file_signature(path))

    def test_default_saves_only_jpeg_next_to_original_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = self.make_session(root)
            output = save_session(session, log=lambda _: None)
            self.assertEqual(set(root.iterdir()), {session.map_path, output})
            original_export = output.read_bytes()
            second = save_session(session, log=lambda _: None)
            self.assertEqual(second.name, "sample_map_marked_2.jpg")
            self.assertEqual(output.read_bytes(), original_export)

    def test_opt_in_deletes_only_source_after_valid_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = self.make_session(root)
            photo = root/"photo.tif"
            photo.write_bytes(b"keep input photo")
            output = save_session(session, delete_original=True, log=lambda _: None)
            self.assertFalse(session.map_path.exists())
            self.assertEqual(photo.read_bytes(), b"keep input photo")
            with Image.open(output) as image:
                image.load()
                self.assertEqual(image.size, (150, 100))

    def test_failed_write_or_verification_preserves_original(self):
        for target in ("PIL.Image.Image.save", "PIL.Image.open"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                session = self.make_session(root)
                original = session.map_path.read_bytes()
                with patch(target, side_effect=OSError("simulated save failure")):
                    with self.assertRaises(OSError):
                        save_session(session, delete_original=True, log=lambda _: None)
                self.assertEqual(session.map_path.read_bytes(), original)
                self.assertEqual(list(root.iterdir()), [session.map_path])

    def test_failed_detail_export_preserves_original(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = self.make_session(root)
            with patch("flake_locator.tifffile.imwrite", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_session(session, crops=True, delete_original=True, log=lambda _: None)
            self.assertTrue(session.map_path.is_file())
            self.assertFalse(list(root.glob("*detail.tif")))

    def test_changed_source_is_kept(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = self.make_session(root)
            session.map_path.write_bytes(b"a different file replaced the map")
            messages = []
            output = save_session(session, delete_original=True, log=messages.append)
            self.assertTrue(output.exists())
            self.assertEqual(session.map_path.read_bytes(), b"a different file replaced the map")
            self.assertTrue(any("변경" in message for message in messages))

    def test_candidate_shown_only_in_review_until_confirmed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = self.make_session(root)
            result = session.results[0]
            result.status = "candidate"
            plain = np.asarray(annotated(session))
            review = np.asarray(annotated(session, include_candidates=True))
            self.assertFalse(np.any(np.all(plain == [255,153,0], axis=2)))
            self.assertTrue(np.any(np.all(review == [255,153,0], axis=2)))
            with self.assertRaises(ValueError):
                save_session(session, delete_original=True, log=lambda _: None)
            self.assertTrue(session.map_path.exists())
            self.assertFalse(list(root.glob("*.jpg")))
            result.status = "confirmed"
            output = save_session(session, log=lambda _: None)
            self.assertTrue(output.exists())
            self.assertTrue(np.any(np.all(np.asarray(annotated(session)) == [255,32,32], axis=2)))

    def test_unmatched_photo_keeps_source_when_delete_requested(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = self.make_session(root)
            session.results.append(MatchResult("missing.tif", "missing"))
            save_session(session, delete_original=True, log=lambda _: None)
            self.assertTrue(session.map_path.exists())


class GuiTests(unittest.TestCase):
    def setup_photos(self, app, root):
        app.photos = [root/f"photo {i}.tif" for i in range(4)]
        for photo in app.photos:
            Image.new("RGB", (150,100), "gray").save(photo)
        results = [MatchResult(str(p), f"photo_{i}", status=state,
                               corners=[] if state == "unmatched" else [[10,10],[60,10],[60,60],[10,60]])
                   for i,(p,state) in enumerate(zip(app.photos,["candidate","matched","unmatched","candidate"]))]
        app.session = Session(root/"map.tif",150,100,Image.new("RGB", (150,100)),results)
        app.refresh_tree()
        return results

    def test_multi_selection_remove_keeps_files_and_result_alignment(self):
        app = App()
        app.root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as temp:
                results = self.setup_photos(app, Path(temp))
                sources = list(app.photos)
                app.tree.selection_set("1","3")
                app.remove_photo()
                self.assertEqual(app.photos, [sources[0],sources[2]])
                self.assertEqual([r.label for r in app.session.results], ["photo_0","photo_2"])
                self.assertTrue(all(p.exists() for p in sources))
                app.select_all()
                self.assertEqual(len(app.tree.selection()), 2)
                self.assertEqual(str(app.tree.cget("selectmode")), "extended")
                self.assertTrue(app.tree.bind("<Control-a>"))
                self.assertTrue(app.tree.bind("<Delete>"))
                app.remove_photo()
                self.assertFalse(app.photos)
                self.assertFalse(app.session.results)
                self.assertTrue(all(p.exists() for p in sources))
        finally:
            app.root.destroy()

    def test_continuous_review_confirm_exclude_filter_and_back(self):
        app = App()
        app.root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as temp:
                results = self.setup_photos(app, Path(temp))
                app.tree.selection_set("0")
                app.compare()
                review = app.review
                window_id = review.window.winfo_id()
                self.assertEqual(review.indices,[0,1,2,3])
                review.key_confirm(None)
                self.assertEqual(results[0].status,"confirmed")
                self.assertEqual(review.position,1)
                review.key_move(1)
                self.assertEqual(review.position,2)
                self.assertTrue(review.confirm.instate(["disabled"]))
                review.decide("confirm")
                self.assertEqual(review.position,2)
                review.decide("exclude")
                self.assertFalse(results[2].included)
                self.assertEqual(review.position,3)
                self.assertEqual(review.window.winfo_id(),window_id)
                review.only_pending.set(True)
                review.filter_queue()
                self.assertEqual(review.indices,[3])
                review.decide("confirm")
                self.assertEqual(results[3].status,"confirmed")
                self.assertIn("목록 끝",review.heading.get())
                self.assertTrue(review.next.instate(["disabled"]))
                review.move(-1)
                self.assertEqual(review.position,0)
                self.assertIn("직접 확정",review.heading.get())
                review.only_pending.set(False)
                review.filter_queue()
                self.assertEqual(review.indices,[0,1,2,3])
                review.only_pending.set(True)
                review.filter_queue()
                self.assertEqual(review.indices,[])
                self.assertIn("미확정 후보 0장",review.heading.get())
                review.window.destroy()
                app.tree.selection_set("1","3")
                app.compare()
                self.assertEqual(app.review.indices,[1,3])
        finally:
            app.root.destroy()

    def test_skipping_candidate_keeps_it_unconfirmed(self):
        app = App()
        app.root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as temp:
                results = self.setup_photos(app, Path(temp))
                app.tree.selection_set("3")
                app.compare()
                app.review.move(1)
                self.assertEqual(results[3].status,"candidate")
                self.assertIn("미확정 후보 2장",app.review.heading.get())
        finally:
            app.root.destroy()

    def test_dnd_with_spaces_and_duplicate_inputs(self):
        app = App()
        app.root.withdraw()
        try:
            self.assertIsNotNone(app.dnd_type, app.dnd_error)
            with tempfile.TemporaryDirectory() as temp:
                map_path = Path(temp)/"한글 map.tif"
                photo = Path(temp)/"한글 사진 1x5.tif"
                map_path.touch()
                photo.touch()
                # Tcl quoting is the Windows native drop protocol.
                event = SimpleNamespace(data=app.root.tk.call("format", "%s", str(map_path)))
                event.data = "{" + str(map_path) + "}"
                self.assertEqual(app.drop(event, "map"), "copy")
                event.data = "{"+str(photo)+"} {"+str(map_path)+"} {"+str(photo)+"}"
                app.drop(event, "photos")
                self.assertEqual(app.photos, [photo.resolve()])
                app.root.update()
                app.tree.selection_set("0")
                app.remove_photo()
                self.assertEqual(app.photos, [])
                self.assertFalse(app.delete_original.get())
                app.photos = [photo]
                candidate = MatchResult(str(photo), "photo", status="candidate", corners=[[10,10],[60,10],[60,60],[10,60]])
                app.session = Session(map_path,150,100,Image.new("RGB", (150,100)),[candidate])
                app.refresh_tree()
                app.tree.selection_set("0")
                Image.new("RGB", (150,100), "gray").save(photo)
                app.compare()
                comparisons = [child for child in app.root.winfo_children() if isinstance(child, app.tk.Toplevel)]
                self.assertEqual(len(comparisons), 1)
                self.assertEqual(len(comparisons[0].preview_images), 2)
                comparisons[0].destroy()
                app.confirm()
                self.assertEqual(candidate.status, "confirmed")
                self.assertEqual(app.tree.item("0", "values")[1], "직접 확정")
                app.session = object()
                app.delete_original.set(True)
                app.work = lambda task: task()
                with patch("flake_locator.save_session") as save:
                    app.start_save()
                self.assertTrue(save.call_args.kwargs["delete_original"])
                self.assertNotIn("output", save.call_args.kwargs)
        finally:
            app.root.destroy()


if __name__ == "__main__":
    unittest.main()
