import * as React from "react"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import remarkMath from "remark-math"
import rehypeKatex from "rehype-katex"
import "katex/dist/katex.min.css"
import { Badge } from "@/components/ui/badge"
import { cn } from "@/lib/utils"
import {
  FileTextIcon,
  PresentationIcon,
  MicroscopeIcon,
  ChevronRightIcon,
} from "lucide-react"

export type Report = {
  id: string
  title: string
  shortTitle: string
  blurb: string
  audience: string
  length: string
  icon: React.ComponentType<{ className?: string }>
  file: string
}

export const REPORTS: Report[] = [
  {
    id: "exec",
    title: "Executive Briefing & Deck Outline",
    shortTitle: "Executive Briefing",
    blurb:
      "Decision-ready guidance plus a 12-slide narrative for infra leadership and TCO planners.",
    audience: "Leadership",
    length: "~12 min",
    icon: PresentationIcon,
    file: "/reports/executive-briefing.md",
  },
  {
    id: "deep",
    title: "Deep Research Report",
    shortTitle: "Deep Research",
    blurb:
      "Concise, citation-heavy synthesis covering memory hierarchy, frameworks, hardware, and TCO.",
    audience: "Architects",
    length: "~25 min",
    icon: MicroscopeIcon,
    file: "/reports/deep-research-report.md",
  },
  {
    id: "tech",
    title: "Comprehensive Technical Reference",
    shortTitle: "Technical Reference",
    blurb:
      "Full long-form reference for senior infra engineers — frameworks, perf modeling, failure modes.",
    audience: "Engineers",
    length: "~75 min",
    icon: FileTextIcon,
    file: "/reports/technical-reference.md",
  },
]

interface ReportsViewProps {
  reportId: string
}

function sanitizeMarkdown(raw: string): string {
  // Strip Anthropic Research private-use unicode wrappers and citation
  // residue; convert LaTeX delimiters to remark-math format.
  return raw
    .replace(/[-]+/g, "")
    .replace(/cite(?:turn\d+(?:search|view|news)\d+)+/g, "")
    .replace(/(?:turn\d+(?:search|view|news)\d+)+/g, "")
    .replace(/\\\[\s*\n?/g, "\n$$$$\n")
    .replace(/\n?\s*\\\]/g, "\n$$$$\n")
    .replace(/\\\(/g, "$$")
    .replace(/\\\)/g, "$$")
}

function slugify(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, "")
    .replace(/\s+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")
}

type Heading = { id: string; text: string; level: 2 | 3 }

function extractHeadings(markdown: string): Heading[] {
  const out: Heading[] = []
  const seen = new Map<string, number>()
  let inCode = false
  for (const line of markdown.split("\n")) {
    if (line.trim().startsWith("```")) {
      inCode = !inCode
      continue
    }
    if (inCode) continue
    const m = /^(#{2,3})\s+(.+?)\s*$/.exec(line)
    if (!m) continue
    const level = m[1].length as 2 | 3
    const text = m[2].replace(/[*_`]/g, "").trim()
    let id = slugify(text)
    const count = seen.get(id) ?? 0
    seen.set(id, count + 1)
    if (count > 0) id = `${id}-${count}`
    out.push({ id, text, level })
  }
  return out
}

export function ReportsView({ reportId }: ReportsViewProps) {
  const active = REPORTS.find((r) => r.id === reportId) ?? REPORTS[0]
  const [content, setContent] = React.useState<string>("")
  const [loading, setLoading] = React.useState<boolean>(true)
  const [activeHeading, setActiveHeading] = React.useState<string>("")
  const articleRef = React.useRef<HTMLElement | null>(null)

  React.useEffect(() => {
    let cancelled = false
    setLoading(true)
    fetch(active.file)
      .then((r) => r.text())
      .then((text) => {
        if (!cancelled) {
          setContent(sanitizeMarkdown(text))
          setLoading(false)
          window.scrollTo({ top: 0, behavior: "instant" })
        }
      })
      .catch(() => {
        if (!cancelled) {
          setContent("# Failed to load report")
          setLoading(false)
        }
      })
    return () => {
      cancelled = true
    }
  }, [active.file])

  const headings = React.useMemo(
    () => (content ? extractHeadings(content) : []),
    [content]
  )

  // Apply slug IDs to rendered headings + IntersectionObserver for active state.
  React.useEffect(() => {
    if (!articleRef.current || loading) return
    const article = articleRef.current

    // Walk H2/H3 and assign IDs based on text.
    const seen = new Map<string, number>()
    const nodes = article.querySelectorAll<HTMLElement>("h2, h3")
    nodes.forEach((node) => {
      const text = node.textContent ?? ""
      let id = slugify(text)
      const count = seen.get(id) ?? 0
      seen.set(id, count + 1)
      if (count > 0) id = `${id}-${count}`
      node.id = id
      node.style.scrollMarginTop = "5rem"
    })

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting)
        if (visible.length > 0) {
          const sorted = visible.sort(
            (a, b) => a.boundingClientRect.top - b.boundingClientRect.top
          )
          setActiveHeading(sorted[0].target.id)
        }
      },
      { rootMargin: "-80px 0px -70% 0px", threshold: 0 }
    )
    nodes.forEach((node) => observer.observe(node))
    return () => observer.disconnect()
  }, [content, loading])

  const Icon = active.icon

  return (
    <div className="-mx-4 lg:-mx-8">
      <div className="mx-auto grid w-full max-w-7xl gap-12 px-6 lg:grid-cols-[minmax(0,1fr)_220px] lg:px-10 xl:gap-16">
        <div className="min-w-0">
          <header className="mb-10 flex flex-col gap-4">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span className="font-medium">Research</span>
              <ChevronRightIcon className="size-3" />
              <span className="text-foreground">Reports</span>
            </div>
            <div className="flex items-start gap-3">
              <Icon className="mt-1 size-6 text-primary" />
              <div className="flex flex-col gap-2">
                <h1 className="font-heading text-3xl font-semibold tracking-tight md:text-4xl">
                  {active.title}
                </h1>
                <p className="text-lg text-muted-foreground">{active.blurb}</p>
                <div className="flex items-center gap-2 pt-1">
                  <Badge variant="secondary">{active.audience}</Badge>
                  <Badge variant="outline">{active.length}</Badge>
                </div>
              </div>
            </div>
          </header>

          <article ref={articleRef} className="markdown">
            {loading ? (
              <p className="text-muted-foreground">Loading…</p>
            ) : (
              <ReactMarkdown
                remarkPlugins={[remarkGfm, remarkMath]}
                rehypePlugins={[rehypeKatex]}
              >
                {content}
              </ReactMarkdown>
            )}
          </article>
        </div>

        <aside className="hidden lg:block">
          <div className="sticky top-20">
            <p className="mb-3 text-sm font-medium">On this page</p>
            <nav>
              <ul className="flex flex-col gap-1 border-l text-sm">
                {headings.map((h) => (
                  <li key={h.id}>
                    <a
                      href={`#${h.id}`}
                      onClick={(e) => {
                        e.preventDefault()
                        const el = document.getElementById(h.id)
                        if (el) {
                          el.scrollIntoView({ behavior: "smooth", block: "start" })
                          window.history.replaceState(null, "", `#${h.id}`)
                        }
                      }}
                      className={cn(
                        "block border-l py-1 transition-colors",
                        h.level === 2 ? "-ml-px pl-4" : "-ml-px pl-7",
                        activeHeading === h.id
                          ? "border-primary font-medium text-foreground"
                          : "border-transparent text-muted-foreground hover:text-foreground"
                      )}
                    >
                      {h.text}
                    </a>
                  </li>
                ))}
              </ul>
            </nav>
          </div>
        </aside>
      </div>
    </div>
  )
}
