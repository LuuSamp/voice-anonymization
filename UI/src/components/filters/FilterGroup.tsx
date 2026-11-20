import type { ReactNode } from "react";

type Props = {
  title: string;
  helper?: string;
  children: ReactNode;
  className?: string;
};

export default function FilterGroup({ title, helper, children, className }: Props) {
  return (
    <div className={["filter-group", className].filter(Boolean).join(" ")}>
      <p className="filter-group-heading">{title}</p>
      {helper ? <p className="filter-group-helper">{helper}</p> : null}
      {children}
    </div>
  );
}
