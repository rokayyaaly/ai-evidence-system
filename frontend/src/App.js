import { useRef } from "react";
import "./App.css";
import Analyzer, { SAMPLES } from "./components/Analyzer";
import CompareSlider from "./components/CompareSlider";
import useTheme from "./useTheme";
import {
  ArrowIcon,
  AudioIcon,
  CheckCircleIcon,
  EyeIcon,
  HashIcon,
  ImageIcon,
  LockIcon,
  MoonIcon,
  ShieldIcon,
  SparkIcon,
  SunIcon,
  UploadIcon,
  VideoIcon,
} from "./components/Icons";

const BAND = [
  [ImageIcon, "Clone detection", "Finds objects copied, duplicated or hidden inside a photo."],
  [SparkIcon, "AI-image detector", "A trained model looks for the pixel traces image generators leave."],
  [AudioIcon, "Audio splice analysis", "Hears noise-floor jumps, inserted silence and cut clicks."],
  [HashIcon, "Chain of custody", "Every file is fingerprinted with SHA-256 the moment it arrives."],
];

const PLATFORM = [
  {
    Icon: ImageIcon,
    title: "Photo forensics",
    text: "Copy-move detection, error level analysis, sensor-noise consistency and metadata inspection.",
    note: "Clone maps and heatmaps show exactly where to look.",
    image: "/showcase/photo-analysis.jpg",
  },
  {
    Icon: VideoIcon,
    title: "Video integrity",
    text: "Finds hidden cuts in footage that should be one take, frozen or duplicated frames and re-encoding traces.",
    note: "A timeline marks every suspicious moment.",
    image: "/showcase/frames.jpg",
  },
  {
    Icon: AudioIcon,
    title: "Audio authenticity",
    text: "Detects background-noise jumps where recordings were joined, digital silence and splice clicks.",
    note: "A spectrogram shows each edit point.",
    image: "/showcase/spectrogram.jpg",
  },
  {
    Icon: SparkIcon,
    title: "AI-generation detection",
    text: "A neural network trained on real and AI-generated images, plus C2PA and generator metadata checks.",
    note: "Its measured accuracy is shown with every result.",
    image: "/showcase/ela-heatmap.jpg",
  },
];

const STEPS = [
  ["Upload", "Drop in a photo, video or recording. It is identified by its content, not its name."],
  ["Fingerprint", "A SHA-256 hash and timestamp record exactly which file was received."],
  ["Analyse", "Independent forensic checks and the AI detector run in a few seconds."],
  ["Review", "Read a risk score, every finding in plain language and the visual evidence."],
];

const PRINCIPLES = [
  ["Every finding is explained", "Each check says what it measured, what it found and why it matters."],
  ["Limits are stated openly", "Reports say what a check cannot see, and how accurate the AI model is."],
  ["People make the decision", "A score shows where to look. A qualified examiner confirms what matters."],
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

function Brand() {
  return (
    <a className="brand" href="#top">
      <img className="brand-logo" src="/logo.svg" alt="" width="34" height="34" />
      <span className="brand-name">
        Veri<span className="brand-accent">trace</span>
      </span>
    </a>
  );
}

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
          <Brand />
          <div className="nav-links">
            <a href="#platform">Platform</a>
            <a href="#how">How it works</a>
            <a href="#trust">Built for trust</a>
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
          <button className="btn dark small" onClick={() => scrollTo("analyze")}>
            Analyse a file <ArrowIcon width={16} height={16} />
          </button>
        </div>
      </nav>

      <header className="hero no-print" id="top">
        <div className="container hero-grid">
          <div className="hero-copy">
            <span className="pill"><span className="pill-dot" /> AI-powered media forensics</span>
            <h1>
              See what was changed.{" "}
              <span className="accent">Know what is real.</span>
            </h1>
            <p className="lead">
              Veritrace checks photos, video and audio for cloned objects, hidden cuts, spliced
              recordings and AI-generated content, and explains every finding in plain language
              with a verifiable chain of custody.
            </p>
            <div className="hero-cta">
              <button className="btn primary" onClick={() => scrollTo("analyze")}>
                Start analysing <ArrowIcon width={16} height={16} />
              </button>
              <button className="btn outline" onClick={() => trySample(0)}>
                Try a sample
              </button>
            </div>
            <ul className="checks-inline">
              <li><CheckCircleIcon /> Files never stored</li>
              <li><CheckCircleIcon /> SHA-256 chain of custody</li>
              <li><CheckCircleIcon /> Free, no sign-up</li>
            </ul>
          </div>

          <div className="hero-visual">
            <div className="workspace">
              <div className="ws-bar">
                <span className="ws-title"><span className="pill-dot" /> Case workspace</span>
                <span className="ws-tag">Sample report</span>
              </div>
              <div className="ws-body">
                <div className="ws-head">
                  <div>
                    <span className="ws-case">CASE 7F3A-91C2</span>
                    <strong>canal-photo.jpg</strong>
                  </div>
                  <span className="status bad">Likely manipulated</span>
                </div>
                <CompareSlider
                  before="/showcase/tampered.jpg"
                  after="/showcase/clone-map.jpg"
                  beforeLabel="Submitted photo"
                  afterLabel="Clone map"
                  alt="A canal photo where one boat has been copied into the water"
                />
                <div className="ws-stats">
                  <div><span>Risk score</span><strong className="bad-text">90</strong></div>
                  <div><span>Checks run</span><strong>5</strong></div>
                  <div><span>Findings</span><strong>2</strong></div>
                </div>
              </div>
            </div>
            <div className="custody-card">
              <span className="custody-label">Custody trace</span>
              <ol>
                <li>File received</li>
                <li>SHA-256 recorded</li>
                <li>Checks complete</li>
                <li>Report ready</li>
              </ol>
            </div>
          </div>
        </div>
      </header>

      <section className="band no-print">
        <div className="container band-grid">
          <div className="band-intro">
            <span className="kicker light">Forensics, not guesswork</span>
            <h2>Every verdict should come with its evidence.</h2>
          </div>
          <div className="band-cards">
            {BAND.map(([Icon, title, text]) => (
              <div className="band-card" key={title}>
                <Icon />
                <strong>{title}</strong>
                <p>{text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="section no-print" id="platform">
        <div className="container">
          <div className="split-head">
            <div>
              <span className="kicker">The platform</span>
              <h2>One report for every kind of digital evidence.</h2>
            </div>
            <p>
              Veritrace combines classic forensic techniques with a trained AI detector, and
              keeps the evidence behind each result visible. The images below are real output
              from the analyser.
            </p>
          </div>
          <div className="feature-grid">
            {PLATFORM.map(({ Icon, title, text, note, image }, i) => (
              <article className="feature" key={title}>
                <div className="feature-top">
                  <span className="feature-num">{String(i + 1).padStart(2, "0")}</span>
                  <span className="feature-icon"><Icon /></span>
                </div>
                <h3>{title}</h3>
                <p>{text}</p>
                <p className="feature-note">{note}</p>
                <div className="feature-media">
                  <img src={image} alt="" loading="lazy" />
                </div>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section className="section tinted no-print" id="how">
        <div className="container">
          <div className="section-head">
            <span className="kicker">How it works</span>
            <h2>From upload to report in four steps.</h2>
            <p>Most files are analysed in a few seconds. Nothing is kept after the report is built.</p>
          </div>
          <div className="steps">
            {STEPS.map(([title, text], i) => (
              <div className="step" key={title}>
                <span className="step-num">{String(i + 1).padStart(2, "0")}</span>
                <h3>{title}</h3>
                <p>{text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="section" id="analyze">
        <div className="container">
          <div className="section-head no-print">
            <span className="kicker">Analyse</span>
            <h2>Check a file now.</h2>
            <p>Free and private. Results usually arrive within a few seconds.</p>
          </div>
          <Analyzer ref={analyzer} />
        </div>
      </section>

      <section className="section tinted no-print" id="trust">
        <div className="container trust-grid">
          <div className="quote-card">
            <span className="quote-icon"><ShieldIcon /></span>
            <div>
              <span className="kicker light">Our principle</span>
              <blockquote>"Show the evidence. State the limits. Leave the judgement to people."</blockquote>
              <span className="quote-by">How Veritrace reports results</span>
            </div>
          </div>
          <div>
            <span className="kicker">Built for trust</span>
            <h2>Forensics that supports your judgement.</h2>
            <p className="muted">
              Editing tools and generative AI make convincing fakes easy to produce and hard to
              spot by eye. Veritrace gives anyone a fast, explained first opinion, using the same
              techniques forensic examiners use.
            </p>
            <ul className="principles">
              {PRINCIPLES.map(([title, text]) => (
                <li key={title}>
                  <CheckCircleIcon />
                  <div>
                    <strong>{title}</strong>
                    <span>{text}</span>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </section>

      <section className="section no-print" id="uses">
        <div className="container">
          <div className="section-head">
            <span className="kicker">Who it's for</span>
            <h2>Made for people who need to be sure.</h2>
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

      <section className="section tinted no-print" id="faq">
        <div className="container narrow">
          <div className="section-head">
            <span className="kicker">FAQ</span>
            <h2>Common questions.</h2>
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

      <section className="cta no-print">
        <div className="container cta-inner">
          <div>
            <h2>Have a file you're not sure about?</h2>
            <p>Get an explained forensic report in seconds. Free, private, no sign-up.</p>
          </div>
          <div className="hero-cta">
            <button className="btn primary" onClick={() => scrollTo("analyze")}>
              <UploadIcon width={16} height={16} /> Upload a file
            </button>
            <button className="btn outline-light" onClick={() => trySample(1)}>
              <EyeIcon width={16} height={16} /> See a sample report
            </button>
          </div>
        </div>
      </section>

      <footer className="footer no-print">
        <div className="container footer-inner">
          <div className="footer-brand">
            <Brand />
            <p>
              Automated forensic screening. Results point to areas worth examining and are not
              proof of authenticity or manipulation.
            </p>
          </div>
          <div className="footer-links">
            <strong>Product</strong>
            <a href="#platform">Platform</a>
            <a href="#how">How it works</a>
            <a href="#analyze">Analyse a file</a>
          </div>
          <div className="footer-links">
            <strong>Trust</strong>
            <a href="#trust">Our principles</a>
            <a href="#faq">FAQ</a>
            <a href="/privacy.html">Privacy</a>
            <span className="footer-meta"><LockIcon width={14} height={14} /> Files never stored</span>
          </div>
        </div>
        <div className="container footer-bottom">
          <span>© {new Date().getFullYear()} Veritrace</span>
          <span>Photos: Unsplash via Lorem Picsum</span>
        </div>
      </footer>
    </>
  );
}
