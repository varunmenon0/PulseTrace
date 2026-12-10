"""Command line demo and real-video analysis."""
import argparse
import json
import importlib.metadata
from pathlib import Path
from .pipeline import extract_video, analyze_extraction
from .report import write_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="PulseTrace: estimate heart rate from facial video using rPPG")
    sub = parser.add_subparsers(dest="command", required=True)
    real = sub.add_parser("analyze", help="Analyze a single-person video with MediaPipe")
    real.add_argument("video", type=Path)
    real.add_argument("--model", type=Path, required=True)
    real.add_argument("--max-seconds", type=float)
    real.add_argument("--regional-quality", action="store_true", help="Write experimental local-region versus global quality comparison")
    real.add_argument("--sampling", choices=["landmarks", "template", "fractional"], default="landmarks")
    real.add_argument("--overlay", action="store_true", help="Write annotated tracking.avi (contains face video)")
    demo = sub.add_parser("demo", help="Synthetic video integration demo; no model required")
    demo.add_argument("--bpm", type=float, default=72)
    demo.add_argument("--end-bpm", type=float, help="End rate for a phase-continuous linear controlled pulse ramp")
    demo.add_argument("--seconds", type=float, default=20)
    demo.add_argument("--fps", type=float, default=30)
    from .controlled import PROFILES
    demo.add_argument("--profile", choices=["standard", *PROFILES],
                      default="standard", help="Controlled profiles render a face with lossless skin-localized pulse modulation")
    for cmd in (real, demo):
        cmd.add_argument("--patches", action="store_true", help="Compare 12 patches with three parent regions")
        cmd.add_argument("--track", action="store_true", help="Export quality-gated pulse trends in 12-second windows stepped every 6 seconds")
        cmd.add_argument("--window-policy", choices=['full','continuous'],default='full',
                         help="With --track, optionally select >=10 contiguous clean seconds within each 12-second window")
        cmd.add_argument("--consensus", choices=["patch", "zone"], default="patch",
                         help="Twelve-patch vote policy; zone uses one vote per supported parent region")
        cmd.add_argument("--output", type=Path, default=Path("outputs/run"))
        cmd.add_argument("--method", choices=["green", "pos"], default="pos")
        cmd.add_argument("--min-seconds", type=float, default=10)
        cmd.add_argument("--max-gap", type=float, default=.25)
    diagnostic = sub.add_parser("diagnose", help="Inspect existing RGB CSV; no video/model needed")
    diagnostic.add_argument("rgb_csv", type=Path)
    diagnostic.add_argument("--output", type=Path, default=Path("outputs/diagnostics"))
    diagnostic.add_argument("--window-seconds", type=float, default=12)
    diagnostic.add_argument("--step-seconds", type=float, default=6)
    evaluate = sub.add_parser("evaluate", help="Compare RGB windows with synchronized reference BPM CSV")
    evaluate.add_argument("rgb_csv", type=Path)
    evaluate.add_argument("reference_csv", type=Path)
    evaluate.add_argument("--reference-offset", type=float, required=True,
                          help="reference time = video time + this offset (seconds)")
    evaluate.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    segments = sub.add_parser("segments", help="Exclude motion/area spikes and analyze separate usable sections")
    segments.add_argument("rgb_csv", type=Path)
    segments.add_argument("--output", type=Path, default=Path("outputs/segments"))
    segments.add_argument("--min-seconds", type=float, default=10.)
    segments.add_argument("--buffer-seconds", type=float, default=.5)
    replay = sub.add_parser('replay', help='Replay video frame by frame through the rolling live engine')
    replay.add_argument('video', type=Path)
    tracker = replay.add_mutually_exclusive_group(required=True)
    tracker.add_argument('--model', type=Path)
    tracker.add_argument('--fixture-profile', choices=list(PROFILES),
                         help='Known synthetic fixture geometry only; never use for natural video')
    replay.add_argument('--verify-batch', action='store_true',
                        help='Retain all sampled measurements for an identical-sample batch comparison')
    live = sub.add_parser('webcam', help='Estimate completed-window pulse from a local camera')
    live.add_argument('--model', type=Path, required=True)
    live.add_argument('--camera', type=int, default=0)
    resolution=live.add_mutually_exclusive_group()
    resolution.add_argument('--capture-size',nargs=2,type=int,default=(640,480),metavar=('WIDTH','HEIGHT'),
                            help='Request capture size and limit processing dimensions (default: 640 480)')
    resolution.add_argument('--native-resolution',action='store_true',help='Use camera-native dimensions without software downscaling')
    live.add_argument('--seconds', type=float, help='Stop after this many wall-clock seconds')
    live.add_argument('--no-preview', action='store_true', help='Console only; stop with Ctrl+C')
    live.add_argument('--camera-controls',choices=['auto-lock','off'],default='auto-lock',
                      help='After preparation, lock and verify supported native camera modes (default: auto-lock)')
    live.add_argument('--prepare-seconds',type=float,default=3.,help='Initial face-in-view settling time (default: 3 seconds)')
    live.add_argument('--update-seconds',type=float,choices=[2.,6.],default=2.,help='Rolling result refresh interval; each window remains 12 seconds')
    live.add_argument('--contour-fallback', action='store_true',
                      help='Try contour sampling when larger-face signal is weak and recent strong readings agree')
    live.add_argument('--smooth-readings', action=argparse.BooleanOptionalAction, default=True,
                      help='Display the median of up to three recent fresh readings (default: on)')
    live.add_argument('--confirm-readings', action='store_true',
                      help='Show a fresh BPM after two consecutive window estimates agree within 5 BPM')
    live.add_argument('--hold-seconds',type=float,default=6.,
                      help='Maximum age of a retained accepted estimate during brief signal gaps; 0 disables (default: 6 seconds)')
    live.add_argument('--face-sampling-comparison',nargs='?',choices=['geometry','skin-glare'],const='geometry',default=False,
                      help='Record a same-frame comparison: geometry (default) or skin-glare; keep live BPM unchanged')
    live.add_argument('--background-roi',nargs=4,type=float,metavar=('X','Y','WIDTH','HEIGHT'),
                      help='Record an independent background rectangle (image fractions); no live screening')
    live.add_argument('--tracking-diagnostics',action='store_true',
                      help='Record optional image-motion versus landmark diagnostics; no changes to pulse rules')
    for cmd, folder in ((replay, 'replay'), (live, 'webcam')):
        cmd.add_argument('--primary-source',choices=['patches','face-skin'],default='face-skin',
                         help='Main source (default: larger-face POS); patches selects the original research estimator')
        cmd.add_argument('--face-skin-diagnostic',action='store_true',
                         help='Record larger-face POS comparison; patches remain main unless --primary-source face-skin')
        cmd.add_argument('--comparison-diagnostics',action='store_true',default=None,
                         help='Research only: also sample patches and run regional/patch comparisons')
        cmd.add_argument('--min-peak-fraction',type=float,default=.35,
                         help='Spectral concentration cutoff, e.g. 0.30; not calibrated confidence')
        cmd.add_argument('--sampling', choices=['landmarks', 'fractional'], default='fractional')
        cmd.add_argument('--method', choices=['pos', 'green'], default='pos')
        cmd.add_argument('--consensus', choices=['patch', 'zone'], default='patch')
        cmd.add_argument('--window-policy', choices=['full', 'continuous'], default='continuous')
        cmd.add_argument('--output', type=Path, default=Path('outputs')/folder)
        cmd.add_argument('--agreement-policy', choices=['off','flag','require','regional-tiebreak'], default='flag',
                         help='Policy for larger-face POS/green disagreement; regional-tiebreak checks the last four seconds of clean regional RGB')
        cmd.add_argument('--stability-policy', choices=['off','flag'], default='off',
                         help='Experimental raw-RGB and temporal flags; requires --primary-source face-skin')
    saved = sub.add_parser('replay-samples', help='Reprocess saved RGB/geometry samples without a camera')
    saved.add_argument('samples', type=Path)
    saved.add_argument('--primary-source',choices=['patches','face-skin'],default=None,
                       help='Override archived main source; face-skin requires saved larger-face RGB')
    saved.add_argument('--comparison-diagnostics',action=argparse.BooleanOptionalAction,default=None,
                       help='Restore archived comparison mode; --no-comparison-diagnostics selects the lean larger-face path')
    saved.add_argument('--min-peak-fraction',type=float,default=None,
                       help='Override saved spectral cutoff; omitted preserves archived setting')
    saved.add_argument('--output', type=Path, default=Path('outputs/sample-replay'))
    saved.add_argument('--method', choices=['pos','green'], default=None)
    saved.add_argument('--consensus', choices=['patch','zone'], default=None)
    saved.add_argument('--window-policy', choices=['full','continuous'], default=None)
    saved.add_argument('--verify-batch', action='store_true')
    saved.add_argument('--update-seconds',type=float,choices=[2.,6.],default=None,help='Override archived refresh interval')
    saved.add_argument('--agreement-policy', choices=['off','flag','require','regional-tiebreak'], default=None,
                       help='Default: restore archived policy; archives without a policy use off')
    saved.add_argument('--stability-policy', choices=['off','flag'], default=None,
                       help='Restore archived policy unless overridden; flag requires face-skin primary source')
    args = parser.parse_args(argv)
    if args.command in ('webcam','replay','replay-samples') and args.primary_source=='face-skin' and args.method=='green':
        parser.error('The face-skin primary source requires --method pos')
    if args.command in ('webcam','replay','replay-samples') and args.stability_policy=='flag' and args.primary_source=='patches':
        parser.error('The stability policy requires --primary-source face-skin')
    if args.command in ('webcam','replay','replay-samples') and args.agreement_policy=='require' and args.primary_source=='patches':
        parser.error('Required agreement needs --primary-source face-skin')
    if args.command in ('webcam', 'replay', 'replay-samples') and args.agreement_policy == 'regional-tiebreak':
        if args.primary_source == 'patches' or args.window_policy == 'full':
            parser.error('Regional tiebreak requires face-skin primary and continuous windows')
    if args.command=='webcam':
        if args.contour_fallback and (args.primary_source != 'face-skin' or args.window_policy != 'continuous'
                                      or args.stability_policy != 'off' or args.face_sampling_comparison):
            parser.error('Contour fallback requires face-skin, continuous windows, stability off and no face sampling comparison')
        if args.face_sampling_comparison and args.primary_source!='face-skin':
            parser.error('Face sampling comparison requires --primary-source face-skin')
        if args.face_sampling_comparison and (args.method!='pos' or args.agreement_policy!='flag' or args.stability_policy!='off'):
            parser.error('Face sampling comparison requires POS, agreement flag and stability off')
        import math
        if not math.isfinite(args.prepare_seconds) or not 0<=args.prepare_seconds<=30:
            parser.error('Preparation time must be between 0 and 30 seconds')
        if args.camera_controls=='auto-lock' and args.prepare_seconds==0:
            parser.error('Camera locking requires preparation; use --camera-controls off to skip it')
        from .display_hold import HoldLastEstimate
        try:HoldLastEstimate(args.hold_seconds)
        except ValueError as exc:parser.error(str(exc))
        from .capture import validate_capture_size
        try:args.capture_size=validate_capture_size(None if args.native_resolution else args.capture_size)
        except ValueError as exc:parser.error(str(exc))
    if args.command=='webcam' and args.background_roi is not None:
        from .background import validate_roi
        try:validate_roi(args.background_roi)
        except ValueError as exc:parser.error(str(exc))
    if args.command in ("analyze", "demo") and args.track and not args.patches:
        parser.error("--track requires --patches")
    if args.command in ('analyze','demo') and args.window_policy != 'full' and not args.track:
        parser.error('--window-policy continuous requires --track')
    if args.command == "demo" and args.end_bpm is not None and args.profile == "standard":
        parser.error("--end-bpm requires a controlled profile such as --profile clean")
    if args.command in ("analyze", "demo") and args.consensus == "zone" and not args.patches:
        parser.error("--consensus zone requires --patches")
    if args.command == "analyze" and args.regional_quality and not args.patches:
        parser.error("--regional-quality requires --patches for the layout comparison")
    try:
        if args.command == 'replay-samples':
            from .live import replay_samples
            summary = replay_samples(args.samples, args.output, method=args.method, consensus=args.consensus,
                                     window_policy=args.window_policy, verify=args.verify_batch,
                                     agreement_policy=args.agreement_policy,min_peak_fraction=args.min_peak_fraction,primary_source=args.primary_source,
                                     stability_policy=args.stability_policy,comparison_diagnostics=args.comparison_diagnostics,
                                     step_seconds=args.update_seconds)
            print(json.dumps(summary, indent=2))
            return 0 if summary['estimated_windows'] else 2
        if args.command in ('replay', 'webcam'):
            from contextlib import nullcontext
            from .live import replay as run_replay, webcam as run_webcam
            options = dict(sampling=args.sampling, method=args.method, consensus=args.consensus,
                           window_policy=args.window_policy, agreement_policy=args.agreement_policy,
                           min_peak_fraction=args.min_peak_fraction,face_skin_diagnostic=args.face_skin_diagnostic,primary_source=args.primary_source,
                           stability_policy=args.stability_policy,comparison_diagnostics=args.comparison_diagnostics)
            synthetic = args.command == 'replay' and args.fixture_profile is not None
            if synthetic:
                from .controlled import ControlledTracker
                context = nullcontext(ControlledTracker(profile=args.fixture_profile))
            else:
                from .tracking import FaceTracker
                context = FaceTracker(args.model)
            with context as tracker:
                if args.command == 'replay':
                    summary = run_replay(args.video, tracker, args.output, verify=args.verify_batch,
                                         synthetic=synthetic, **options)
                else:
                    summary = run_webcam(tracker, args.output, device=args.camera, seconds=args.seconds,
                                         preview=not args.no_preview,background_roi=args.background_roi,
                                         tracking_diagnostics=args.tracking_diagnostics,capture_size=args.capture_size,
                                         prepare_seconds=args.prepare_seconds,camera_controls=args.camera_controls,
                                         step_seconds=args.update_seconds,hold_seconds=args.hold_seconds,
                                         face_sampling_comparison=args.face_sampling_comparison,
                                         confirm_readings=args.confirm_readings, contour_fallback=args.contour_fallback,
                                         smooth_readings=args.smooth_readings,
                                         **options)
            print(json.dumps(summary, indent=2))
            return 0 if summary['estimated_windows'] else 2
        if args.command == "segments":
            from .diagnostics import load_rgb_csv
            from .quality import write_segments
            report = write_segments(load_rgb_csv(args.rgb_csv), args.output,
                                    min_seconds=args.min_seconds, buffer_seconds=args.buffer_seconds)
            print(json.dumps(report, indent=2))
            return 0 if report["status"] == "segments_available" else 2
        if args.command == "evaluate":
            from .diagnostics import load_rgb_csv
            from .evaluation import evaluate_csv
            result = evaluate_csv(load_rgb_csv(args.rgb_csv), args.reference_csv, args.output,
                                  reference_offset=args.reference_offset)
            print(json.dumps({"output":str(args.output.resolve()),
                              "metrics":{n:{m:{k:v for k,v in d.items() if k!="windows"}
                                            for m,d in methods.items()} for n,methods in result["regions"].items()}},indent=2))
            return 0
        if args.command == "diagnose":
            from .diagnostics import load_rgb_csv, write_diagnostics
            report = write_diagnostics(load_rgb_csv(args.rgb_csv), args.output,
                                       window_seconds=args.window_seconds, step_seconds=args.step_seconds)
            print(json.dumps({"output": str(args.output.resolve()),
                              "motion_available": all(r["motion_available"] for r in report["regions"].values()),
                              "note": "Diagnostics only; no authenticity or validated pulse verdict"},indent=2))
            return 0
        if args.command == "demo":
            from .synthetic import make_video, SyntheticTracker
            args.output.mkdir(parents=True, exist_ok=True)
            video = args.output / "synthetic.avi"
            if args.profile == "standard":
                make_video(video, bpm=args.bpm, seconds=args.seconds, fps=args.fps)
                tracker = SyntheticTracker()
                metadata = {"synthetic": True, "expected_bpm": args.bpm,
                            "profile": "standard", "tracking": "known fixture geometry; not MediaPipe"}
            else:
                from .controlled import make_controlled_video, ControlledTracker
                metadata = make_controlled_video(video, bpm=args.bpm, seconds=args.seconds,
                                                  fps=args.fps, profile=args.profile,end_bpm=args.end_bpm)
                tracker = ControlledTracker(profile=args.profile)
            extraction = extract_video(video, tracker, patches=args.patches)
            extraction.metadata.update(metadata)
        else:
            from .tracking import FaceTracker
            with FaceTracker(args.model) as tracker:
                extraction = extract_video(args.video, tracker, max_seconds=args.max_seconds, sampling=args.sampling,
                                           overlay_path=args.output/"tracking.avi" if args.overlay else None, patches=args.patches)
            extraction.metadata["synthetic"] = False
            extraction.metadata["tracking"] = "MediaPipe Face Landmarker VIDEO"
        results, failures = analyze_extraction(extraction, method=args.method,
                                               min_seconds=args.min_seconds, max_gap=args.max_gap)
        extraction.metadata["configuration"] = {
            "min_seconds": args.min_seconds, "max_gap_s": args.max_gap,
            "band_bpm": [40, 200], "pos_window_s": 1.6,
            "filter_order": 4, "spectral_peak_fraction_cutoff": .35,
            "consensus_policy": args.consensus,
            "window_policy": args.window_policy,
        }
        extraction.metadata["versions"] = {
            name: importlib.metadata.version(name)
            for name in ("pulsetrace", "numpy", "scipy", "opencv-contrib-python", "mediapipe", "matplotlib")
        }
        summary = write_report(extraction, results, failures, args.output, args.method)
        if args.command == "demo" and args.profile != "standard":
            from .controlled import evaluate_controlled
            check = evaluate_controlled(extraction, tracker.background_rgb, consensus_policy=args.consensus)
            (args.output/"controlled_check.json").write_text(json.dumps(check,indent=2,allow_nan=False)+"\n")
        trend = None
        if args.track or (args.command == "analyze" and args.regional_quality):
            from .regional_quality import write_regional_comparison
            regional = write_regional_comparison(extraction,args.output,consensus_policy=args.consensus,max_gap=args.max_gap)
            if args.track:
                from .trends import write_trend
                if args.window_policy == 'continuous':
                    regional=write_regional_comparison(extraction,args.output,consensus_policy=args.consensus,
                        max_gap=args.max_gap,window_policy='continuous')
                trend = write_trend(regional,args.output)
        console = {"output":str(args.output.resolve()),"regions":summary["regions"],"failures":failures}
        if trend is not None:
            console['tracking'] = trend['metrics']
        print(json.dumps(console,indent=2))
        from .diagnostics import write_diagnostics
        write_diagnostics(extraction, args.output, max_gap=args.max_gap)
        from .quality import write_segments
        segments = write_segments(extraction, args.output, min_seconds=args.min_seconds, max_gap=args.max_gap)
        if args.patches:
            from .patches import write_patch_comparison
            comparison = write_patch_comparison(extraction, segments, args.output,consensus_policy=args.consensus)
            if trend is not None:
                return 0 if trend['metrics'][args.method]['estimated_windows'] else 2
            return 0 if any(row[method]["patch_consensus"]["bpm_candidate"] is not None
                            for row in comparison["segments"] for method in ("green", "pos")) else 2
        return 0 if results and any(r.bpm is not None for r in results.values()) else 2
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"pulsetrace: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
