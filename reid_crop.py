# -------- start: crop & save person image for reID --------
try:
    # make integer coordinates and clamp to frame bounds
    h_frame, w_frame = frame.shape[:2]
    x1i = max(0, int(round(x1)))
    y1i = max(0, int(round(y1)))
    x2i = min(w_frame, int(round(x2)))
    y2i = min(h_frame, int(round(y2)))

    # skip invalid boxes
    if x2i > x1i + 5 and y2i > y1i + 5:  # require at least 5px in each dim
        # optional: pad box by a few pixels (e.g., 5) but keep within image
        pad = 5
        x1p = max(0, x1i - pad)
        y1p = max(0, y1i - pad)
        x2p = min(w_frame, x2i + pad)
        y2p = min(h_frame, y2i + pad)

        person_crop = frame[y1p:y2p, x1p:x2p]  # HxW BGR

        # filename with timestamp and index
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # ms precision
        reid_name = f"reid_{ts}_p{i}.jpg"
        reid_path = os.path.join(output_reid_folder, reid_name)

        # optional: resize to fixed size for reID models (uncomment if desired)
        # person_crop = cv2.resize(person_crop, (128, 256), interpolation=cv2.INTER_LINEAR)

        cv2.imwrite(reid_path, person_crop)
        # debug log
        logging.info("Saved person crop: %s (box: %s,%s,%s,%s)", reid_path, x1p, y1p, x2p, y2p)
    else:
        logging.debug("Skipped tiny/invalid box for person %s: (%s,%s,%s,%s)", i, x1, y1, x2, y2)
except Exception as ex:
    logging.error("Failed to save reID crop for person %s: %s", i, ex)
    logging.error(traceback.format_exc())
# -------- end: crop & save person image for reID --------