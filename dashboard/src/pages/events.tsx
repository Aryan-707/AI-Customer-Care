import { useEffect, useState } from "react"
import { StatusBadge } from "@/components/status-badge"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { api } from "@/lib/api"
import { formatDate, type SupportEvent } from "@/lib/types"

export function EventsPage() {
  const [events, setEvents] = useState<SupportEvent[]>([])
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState("")

  const load = () =>
    api<SupportEvent[]>("/events")
      .then(setEvents)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load events"))

  useEffect(() => {
    load()
  }, [])

  async function checkInbox() {
    setChecking(true)
    setError("")
    try {
      await api("/poll", { method: "POST" })
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to check inbox")
    } finally {
      await load()
      setChecking(false)
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-3">
        <Button onClick={checkInbox} disabled={checking}>
          {checking ? "Checking..." : "Check inbox now"}
        </Button>
      </div>
      {error && (
        <div role="alert" className="rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm">
          {error}
        </div>
      )}
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>ID</TableHead>
            <TableHead>Status</TableHead>
            <TableHead>Attempts</TableHead>
            <TableHead>Error</TableHead>
            <TableHead>Created</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {events.map((event) => (
            <TableRow key={event.id}>
              <TableCell>{event.id}</TableCell>
              <TableCell>
                <StatusBadge status={event.status} />
              </TableCell>
              <TableCell>{event.attempts}</TableCell>
              <TableCell className="max-w-xs truncate" title={event.error ?? undefined}>
                {event.error}
              </TableCell>
              <TableCell>{formatDate(event.created_at)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  )
}
