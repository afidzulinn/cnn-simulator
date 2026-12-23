interface LearningBannerProps {
  badge?: string;
  text: string;
}

export function LearningBanner({
  badge = 'Apa yang sedang terjadi?',
  text,
}: LearningBannerProps) {
  return (
    <div className="learning-banner" role="status" aria-live="polite">
      <span className="learning-badge">{badge}</span>
      <p className="learning-text">{text}</p>
    </div>
  );
}
