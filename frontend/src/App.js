import { useRef } from "react";
import "./App.css";
import Analyzer, { SAMPLES } from "./components/Analyzer";
import CompareSlider from "./components/CompareSlider";
import useTheme from "./useTheme";
import {
  ArrowIcon,
  AudioIcon,
  BoltIcon,
  HashIcon,
  ImageIcon,
  LockIcon,
  MoonIcon,
  ReportIcon,
  ScanIcon,
  SunIcon,
  UploadIcon,
  VideoIcon,
} from "./components/Icons";

const CHECKS = [
  {
    Icon: ImageIcon,
    title: "Photos",
    image: "/showcase/photo-analysis.jpg",
    alt: "A photo fading into its error level analysis heatmap",
    items: [
      "Cloned regions: objects copied, duplicated or hidden",
      "AI-generator traces (C2PA, Stable Diffusion, Midjourney…)",
      "Editing software and date mismatches in metadata",
      "Noise consistency and error level analysis",
    ],
  },
  {
    Icon: VideoIcon,
    title: "Video",
    image: "/showcase/frames.jpg",
    alt: "Frames sampled from a video clip, showing a sudden scene change",
    items: [
      "Hidden cuts in footage that should be one take",
      "Duplicated frames covering removed footage",
      "Cloned regions inside frames",
      "Editing and re-encoding signatures",
    ],
  },
  {
    Icon: AudioIcon,
    title: "Audio",
    image: "/showcase/spectrogram.jpg",
    alt: "Spectrogram of an edited recording",
    items: [
      "Background-noise jumps where audio was joined",
      "Inserted digital silence",
      "Splice clicks from cuts without crossfades",
      "Upsampling from phone-quality sources",
    ],
  },
];

const USES = [
  {
    image: "/showcase/use-journalism.jpg",
    title: "Journalists & fact-checkers",
    text: "Screen photos and clips sent in by sources before they are published.",
  },
  {
    image: "/showcase/use-investigation.jpg",
    title: "Investigators & legal teams",
    text: "Triage digital evidence and record its hash from the moment it is received.",
  },
  {
    image: "/showcase/use-insurance.jpg",
    title: "Insurance & claims",
    text: "Spot edited damage photos and recycled images in claims.",
  },
];

const FAQ = [
  [
    "Is the result proof that a file is fake or genuine?",
    "No. The checks are forensic screening: they show where a file deserves a closer look. Any important decision should be confirmed by a qualified examiner.",
  ],
  [
    "Do you keep my files?",
    "No. On this website files are analysed in memory and discarded. The report gives you the file's SHA-256 hash so you can prove later which exact file was checked.",
  ],
  [
    "What can it not detect yet?",
    "Carefully blended splices, inpainting and AI-cloned voices need further trained models, which are on our roadmap. AI-generated images are checked by a trained detector, but new generators, heavy compression and screenshots can still fool it. Today's checks are strongest on cloned regions, metadata traces and audio edits.",
  ],
  [
    "Why is there a 4 MB limit?",
    "The hosting platform limits upload size. For longer videos, trim a short clip around the moment you want to check.",
  ],
];

export default function App() {
  const analyzer = useRef(null);
  const [theme, toggleTheme] = useTheme();
  const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth" });

  const trySample = (index) => {
    scrollTo("analyze");
    analyzer.current?.trySample(SAMPLES[index]);
  };

  return (
    <>
      <nav className="nav no-print">
        <div className="container nav-inner">
          <a className="brand" href="#top">
            <img className="brand-logo" src="/logo.svg" alt="" width="36" height="36" />
            <span className="brand-name">
              <strong>Evidence</strong><span className="gradient-brand">Auth</span>
            </span>
          </a>
          <div className="nav-links">
            <a href="#how">How it works</a>
            <a href="#checks">What we check</a>
            <a href="#about">About</a>
            <a href="#faq">FAQ</a>
          </div>
          <button
            className="theme-toggle"
            onClick={toggleTheme}
            aria-label={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}
            title={theme === "light" ? "Dark mode" : "Light mode"}
          >
            {theme === "light" ? <MoonIcon /> : <SunIcon />}
          </button>
          <button className="btn primary small" onClick={() => scrollTo("analyze")}>
            Analyse a file
          </button>
        </div>
      </nav>

      <header className="hero no-print" id="top">
        <div className="container hero-grid">
          <div className="hero-copy">
            <span className="eyebrow">AI-assisted digital forensics</span>
            <h1>
              Is your evidence <span className="gradient">real</span>, or has it been tampered with?
            </h1>
            <p className="lead">
              Upload a photo, video or audio recording and get a forensic report in seconds:
              cloned objects, hidden cuts, inserted silence, editing traces and AI-generator
              fingerprints, each explained in plain language.
            </p>
            <div className="hero-cta">
              <button className="btn primary" onClick={() => scrollTo("analyze")}>
                Start analysing <ArrowIcon width={18} height={18} />
              </button>
              <button className="btn ghost" onClick={() => trySample(0)}>
                Try a sample
              </button>
            </div>
            <ul className="trust">
              <li><LockIcon width={16} height={16} /> Files never stored</li>
              <li><HashIcon width={16} height={16} /> SHA-256 chain of custody</li>
              <li><BoltIcon width={16} height={16} /> Free, no sign-up</li>
            </ul>
          </div>

          <div className="hero-visual">
            <CompareSlider
              before="/showcase/tampered.jpg"
              after="/showcase/clone-map.jpg"
              beforeLabel="Submitted photo"
              afterLabel="Analysis"
              alt="A canal photo where one boat has been copied into the water"
            />
            <div className="float-card verdict-chip">
              <span className="dot high" />
              <div>
                <strong>Likely manipulated</strong>
                <span>Risk score 90 / 100</span>
              </div>
            </div>
            <div className="float-card finding-chip">
              <strong>Cloned region found</strong>
              <span>113 matching points share one shift: the boat on the right is a copy.</span>
            </div>
          </div>
        </div>
      </header>

      <section className="stats no-print">
        <div className="container stats-grid">
          <div><strong>3</strong><span>media types</span></div>
          <div><strong>12</strong><span>forensic checks</span></div>
          <div><strong>SHA-256</strong><span>evidence hashing</span></div>
          <div><strong>~3 s</strong><span>per analysis</span></div>
        </div>
      </section>

      <section className="section no-print" id="how">
        <div className="container">
          <div className="section-head">
            <span className="eyebrow">How it works</span>
            <h2>From upload to forensic report in three steps</h2>
          </div>
          <div className="steps">
            {[
              [UploadIcon, "Upload", "Drop in a photo, video or recording. The file is identified by its content, not its name, and fingerprinted with SHA-256."],
              [ScanIcon, "Analyse", "Independent forensic checks look for cloning, splices, cuts, inserted silence, editing software and AI-generation markers."],
              [ReportIcon, "Review", "Get a risk score, every finding explained, visual evidence such as heatmaps and spectrograms, and an exportable report."],
            ].map(([Icon, title, text], i) => (
              <div className="step" key={title}>
                <div className="step-num">{i + 1}</div>
                <div className="step-icon"><Icon /></div>
                <h3>{title}</h3>
                <p>{text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="section alt no-print" id="checks">
        <div className="container">
          <div className="section-head">
            <span className="eyebrow">What we check</span>
            <h2>Built for every kind of digital evidence</h2>
            <p>The images below are real output from the analyser, run on our sample files.</p>
          </div>
          <div className="check-grid">
            {CHECKS.map(({ Icon, title, image, alt, items }) => (
              <article className="check-card" key={title}>
                <div className="check-media">
                  <img src={image} alt={alt} loading="lazy" />
                </div>
                <div className="check-body">
                  <h3><Icon /> {title}</h3>
                  <ul>
                    {items.map((t) => <li key={t}>{t}</li>)}
                  </ul>
                </div>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section className="section" id="analyze">
        <div className="container">
          <div className="section-head no-print">
            <span className="eyebrow">Analyse</span>
            <h2>Check a file now</h2>
            <p>Free and private. Results usually arrive within a few seconds.</p>
          </div>
          <Analyzer ref={analyzer} />
        </div>
      </section>

      <section className="section alt no-print" id="about">
        <div className="container about-grid">
          <div>
            <span className="eyebrow">About</span>
            <h2>Why we built this</h2>
            <p>
              Editing tools and generative AI make convincing fakes easy to produce and hard to
              spot by eye. Evidence Authentication gives anyone a fast first opinion on a
              file, using the same techniques forensic examiners use: copy-move detection,
              error level analysis, sensor-noise and audio-floor consistency, and metadata
              inspection.
            </p>
            <p>
              Every report records the file's cryptographic hash and the time it was received,
              so you can later prove exactly which file was examined. We are honest about
              limits: a score points to where to look; it is not a verdict.
            </p>
          </div>
          <div className="use-grid">
            {USES.map((u) => (
              <figure className="use-card" key={u.title}>
                <img src={u.image} alt="" loading="lazy" />
                <figcaption>
                  <strong>{u.title}</strong>
                  <span>{u.text}</span>
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
      </section>

      <section className="section no-print" id="faq">
        <div className="container narrow">
          <div className="section-head">
            <span className="eyebrow">FAQ</span>
            <h2>Common questions</h2>
          </div>
          <div className="faq">
            {FAQ.map(([q, a]) => (
              <details key={q}>
                <summary>{q}</summary>
                <p>{a}</p>
              </details>
            ))}
          </div>
        </div>
      </section>

      <footer className="footer no-print">
        <div className="container footer-inner">
          <a className="brand" href="#top">
            <img className="brand-logo" src="/logo.svg" alt="" width="36" height="36" />
            <span className="brand-name">
              <strong>Evidence</strong><span className="gradient-brand">Auth</span>
            </span>
          </a>
          <p>
            Automated forensic screening. Results point to areas worth examining and are not
            proof of authenticity or manipulation.
          </p>
          <p className="credits">Photos: Unsplash via Lorem Picsum. © {new Date().getFullYear()} Evidence Authentication.</p>
        </div>
      </footer>
    </>
  );
}
