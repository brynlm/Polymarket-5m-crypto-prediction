import { useState, useEffect } from 'react'
import { useMarketStream } from './hooks/useMarketStream'
import { PriceChart } from './components/PriceChart'
import { OrderBook } from './components/OrderBook'

const INTERVAL_SECS = 5 * 60
const INTERVAL_MS   = INTERVAL_SECS * 1000

function currentSlug() {
  return `btc-updown-5m-${Math.floor(Date.now() / 1000 / INTERVAL_SECS) * INTERVAL_SECS}`
}

function msUntilNextInterval() {
  return INTERVAL_MS - (Date.now() % INTERVAL_MS)
}

const STATUS_DOT: Record<string, string> = {
  connected: 'bg-green-400',
  connecting: 'bg-yellow-400 animate-pulse',
  disconnected: 'bg-gray-500',
  error: 'bg-red-500',
}

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export default function App() {
  const [slug, setSlug] = useState(currentSlug)
  const [modelTrainedAt, setModelTrainedAt] = useState<string | null>(null)

  // Auto-switch at each 5-minute interval boundary
  useEffect(() => {
    let timerId: ReturnType<typeof setTimeout>
    function scheduleNext() {
      timerId = setTimeout(() => {
        setSlug(currentSlug())
        scheduleNext()
      }, msUntilNextInterval())
    }
    scheduleNext()
    return () => clearTimeout(timerId)
  }, [])

  // The backend is on a free Render instance that sleeps when idle and takes
  // ~1 minute to start. Poll the health endpoint until it answers so we can
  // tell visitors it's waking up rather than leaving the page looking broken.
  const [serverReady, setServerReady] = useState(false)
  const [wakeSecs, setWakeSecs] = useState(0)

  useEffect(() => {
    let cancelled = false
    const start = Date.now()
    const tick = setInterval(() => setWakeSecs(Math.floor((Date.now() - start) / 1000)), 1000)

    async function waitForServer() {
      while (!cancelled) {
        try {
          const res = await fetch(`${API_URL}/`, { cache: 'no-store' })
          if (res.ok) {
            if (!cancelled) setServerReady(true)
            return
          }
        } catch {
          // Render's 503 while starting has no CORS headers, so fetch throws — keep waiting
        }
        await new Promise(resolve => setTimeout(resolve, 3000))
      }
    }

    waitForServer().finally(() => clearInterval(tick))
    return () => {
      cancelled = true
      clearInterval(tick)
    }
  }, [])

  useEffect(() => {
    if (!serverReady) return
    fetch(`${API_URL}/api/model_info`)
      .then(res => res.json())
      .then(data => setModelTrainedAt(data.trained_at ?? null))
      .catch(() => setModelTrainedAt(null))
  }, [serverReady])

  const market = useMarketStream(slug)

  const bestBook = (market.upTokenId && market.orderBooks[market.upTokenId]) || Object.values(market.orderBooks)[0]
  const bestBid = bestBook?.bids[0]?.price
  const bestAsk = bestBook?.asks[0]?.price
  const midPrice = bestBid != null && bestAsk != null ? (bestBid + bestAsk) / 2 : null

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-4 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex items-start justify-between mb-5">
        <div>
          <h1 className="text-lg font-bold tracking-tight text-white">Polymarket Dashboard</h1>
          <a
            href={`https://polymarket.com/event/${slug}`}
            target="_blank"
            rel="noopener noreferrer"
            className="text-xs text-gray-500 hover:text-blue-400 mt-0.5 inline-block"
          >
            {slug} ↗
          </a>
        </div>
        <div className="flex flex-col items-end gap-1 mt-1">
          <div className="flex items-center gap-2">
            <div className={`w-2 h-2 rounded-full ${STATUS_DOT[market.status]}`} />
            <span className="text-xs text-gray-400 capitalize">{market.status}</span>
          </div>
          {modelTrainedAt && (
            <span className="text-xs text-gray-600">
              Model retrained: {new Date(modelTrainedAt).toLocaleString()}
            </span>
          )}
        </div>
      </div>

      {/* Cold-start notice */}
      {!serverReady && market.status !== 'connected' && (
        <div className="flex items-start gap-3 mb-4 rounded-lg border border-yellow-700/50 bg-yellow-900/20 p-3">
          <div className="mt-0.5 h-4 w-4 shrink-0 rounded-full border-2 border-yellow-400 border-t-transparent animate-spin" />
          <div className="text-sm">
            <div className="font-medium text-yellow-300">
              Waking up the server… <span className="font-mono text-yellow-500">{wakeSecs}s</span>
            </div>
            <div className="text-xs text-gray-400 mt-0.5">
              {wakeSecs < 90
                ? 'The backend runs on a free hosting tier that sleeps when idle. It usually starts within a minute, and live data will appear automatically.'
                : 'This is taking longer than usual. Hang tight, or try refreshing in a minute.'}
            </div>
          </div>
        </div>
      )}

      {/* Stats row */}
      <div className="grid grid-cols-3 gap-3 mb-4">
        <div className="bg-gray-900 rounded-lg p-3 border border-gray-800">
          <div className="text-xs text-gray-500 mb-1">Best Bid</div>
          <div className="text-2xl font-mono font-semibold text-green-400">
            {bestBid != null ? bestBid.toFixed(4) : '—'}
          </div>
        </div>
        <div className="bg-gray-900 rounded-lg p-3 border border-gray-800">
          <div className="text-xs text-gray-500 mb-1">Mid Price</div>
          <div className="text-2xl font-mono font-semibold text-blue-400">
            {midPrice != null ? midPrice.toFixed(4) : '—'}
          </div>
        </div>
        <div className="bg-gray-900 rounded-lg p-3 border border-gray-800">
          <div className="text-xs text-gray-500 mb-1">Best Ask</div>
          <div className="text-2xl font-mono font-semibold text-red-400">
            {bestAsk != null ? bestAsk.toFixed(4) : '—'}
          </div>
        </div>
      </div>

      {/* Main grid */}
      <div className="grid grid-cols-3 gap-4">
        <div className="col-span-2 bg-gray-900 rounded-lg p-4 border border-gray-800">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-medium text-gray-300">Price History</h2>
            <span className="text-xs text-gray-600">{market.priceHistory.length} points</span>
          </div>
          <PriceChart data={market.priceHistory} predictionHistory={market.predictionHistory} latestPredictions={market.latestPredictions} />
        </div>

        <div className="bg-gray-900 rounded-lg p-4 border border-gray-800">
          <h2 className="text-sm font-medium text-gray-300 mb-3">Order Book</h2>
          <OrderBook books={market.orderBooks} yesTokenId={market.upTokenId} />
        </div>

      </div>
    </div>
  )
}
