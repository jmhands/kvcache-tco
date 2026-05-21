import * as React from "react"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarMenuSub,
  SidebarMenuSubButton,
  SidebarMenuSubItem,
  SidebarProvider,
  SidebarTrigger,
} from "@/components/ui/sidebar"
import { Separator } from "@/components/ui/separator"
import { ReportsView, REPORTS } from "@/components/reports-view"
import { TCOModel } from "@/components/tco-model"
import { StorageModel } from "@/components/storage-model"
import { ThemeToggle } from "@/components/theme-toggle"
import {
  DatabaseIcon,
  BookOpenIcon,
  HardDriveIcon,
  GaugeIcon,
} from "lucide-react"

type Section =
  | { kind: "report"; reportId: string }
  | { kind: "tco" }
  | { kind: "storage" }

export function App() {
  const [section, setSection] = React.useState<Section>({
    kind: "report",
    reportId: REPORTS[0].id,
  })

  const heading =
    section.kind === "report"
      ? REPORTS.find((r) => r.id === section.reportId)?.title ?? "Research"
      : section.kind === "tco"
        ? "KV Cache TCO Model"
        : "Storage Performance Model"

  return (
    <SidebarProvider>
      <Sidebar collapsible="icon">
        <SidebarHeader>
          <div className="flex items-center gap-2 px-2 py-1.5">
            <div className="flex size-7 items-center justify-center rounded-md bg-primary/15 text-primary">
              <DatabaseIcon className="size-4" />
            </div>
            <div className="grid flex-1 text-left leading-tight group-data-[collapsible=icon]:hidden">
              <span className="font-heading text-sm font-semibold">
                KV Cache
              </span>
              <span className="text-xs text-muted-foreground">
                Offload research
              </span>
            </div>
          </div>
        </SidebarHeader>

        <SidebarContent>
          <SidebarGroup>
            <SidebarGroupLabel>Research</SidebarGroupLabel>
            <SidebarGroupContent>
              <SidebarMenu>
                <SidebarMenuItem>
                  <SidebarMenuButton
                    isActive={section.kind === "report"}
                    tooltip="Research reports"
                  >
                    <BookOpenIcon />
                    <span>Reports</span>
                  </SidebarMenuButton>
                  <SidebarMenuSub>
                    {REPORTS.map((r) => (
                      <SidebarMenuSubItem key={r.id}>
                        <SidebarMenuSubButton
                          isActive={
                            section.kind === "report" &&
                            section.reportId === r.id
                          }
                          onClick={() =>
                            setSection({ kind: "report", reportId: r.id })
                          }
                          className="cursor-pointer"
                          title={r.title}
                        >
                          <span>{r.shortTitle}</span>
                        </SidebarMenuSubButton>
                      </SidebarMenuSubItem>
                    ))}
                  </SidebarMenuSub>
                </SidebarMenuItem>
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>

          <SidebarGroup>
            <SidebarGroupLabel>Models</SidebarGroupLabel>
            <SidebarGroupContent>
              <SidebarMenu>
                <SidebarMenuItem>
                  <SidebarMenuButton
                    isActive={section.kind === "tco"}
                    tooltip="TCO model"
                    onClick={() => setSection({ kind: "tco" })}
                    className="cursor-pointer"
                  >
                    <GaugeIcon />
                    <span>TCO model</span>
                  </SidebarMenuButton>
                </SidebarMenuItem>
                <SidebarMenuItem>
                  <SidebarMenuButton
                    isActive={section.kind === "storage"}
                    tooltip="Storage performance"
                    onClick={() => setSection({ kind: "storage" })}
                    className="cursor-pointer"
                  >
                    <HardDriveIcon />
                    <span>Storage performance</span>
                  </SidebarMenuButton>
                </SidebarMenuItem>
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
        </SidebarContent>

        <SidebarFooter>
          <div className="px-2 pb-1 text-[11px] text-muted-foreground group-data-[collapsible=icon]:hidden">
            Press <kbd className="rounded border bg-muted px-1 py-0.5 font-mono text-[10px]">b</kbd>{" "}
            to toggle ·{" "}
            <kbd className="rounded border bg-muted px-1 py-0.5 font-mono text-[10px]">d</kbd>{" "}
            for theme
          </div>
        </SidebarFooter>
      </Sidebar>

      <SidebarInset>
        <header className="sticky top-0 z-10 flex h-14 items-center gap-3 border-b bg-background/95 px-4 backdrop-blur supports-[backdrop-filter]:bg-background/80">
          <SidebarTrigger className="-ml-1" />
          <Separator orientation="vertical" className="h-5" />
          <div className="flex-1">
            <h1 className="font-heading text-base font-semibold tracking-tight">
              {heading}
            </h1>
          </div>
          <ThemeToggle />
        </header>
        <div className="px-4 py-6 lg:px-8 lg:py-8">
          {section.kind === "report" && (
            <ReportsView reportId={section.reportId} />
          )}
          {section.kind === "tco" && <TCOModel />}
          {section.kind === "storage" && <StorageModel />}
        </div>
      </SidebarInset>
    </SidebarProvider>
  )
}

export default App
