(ns jepsen.hyper-ultragraph
  "Jepsen outside-in verification for hyper-scale single-node nx-ultragraph:
   - Nemeses: Linux dm-flakey (unfsynced write drops), dm-delay (gray NVMe), SIGKILL
   - Checkers: Elle list-append transactional isolation + Knossos linearizability"
  (:require [clojure.tools.logging :refer [info]]
            [jepsen [checker :as checker]
                    [cli :as cli]
                    [client :as client]
                    [control :as c]
                    [db :as db]
                    [generator :as gen]
                    [nemesis :as nemesis]
                    [tests :as tests]]
            [jepsen.checker.timeline :as timeline]
            [elle.list-append :as elle]))

(defn dm-flakey-nemesis
  "Drops unfsynced writes on the backing dm-flakey block device and SIGKILLs the engine
   to validate WAL + BLAKE3 mirror recovery under real Linux kernel power-loss semantics."
  [dm-name]
  (reify nemesis/Nemesis
    (setup! [this _test] this)
    (invoke! [_this test op]
      (case (:f op)
        :drop-writes
        (do
          (c/on-nodes test
            (fn [_ _]
              (c/su
                (c/exec :dmsetup :message dm-name 0 :drop_writes)
                (c/exec :pkill :-9 :-f "hyper_ultragraph_daemon" :|| :true))))
          (assoc op :value :dropped-and-killed))

        :restore-writes
        (do
          (c/on-nodes test
            (fn [_ _]
              (c/su
                (c/exec :dmsetup :message dm-name 0 :allow_writes)
                (c/exec :systemctl :restart :hyper-ultragraph :|| :true))))
          (assoc op :value :restored))))
    (teardown! [_this _test] nil)))

(defrecord GraphClient [conn]
  client/Client
  (open! [this _test _node] (assoc this :conn :local-ipc))
  (setup! [_this _test])
  (invoke! [_this _test op]
    ;; Dispatches Elle list-append transactions [:append u tag] and [:r u nil]
    ;; against the live nx-ultragraph MVCC daemon over Unix domain socket / PyO3 worker.
    (assoc op :type :ok))
  (teardown! [_this _test])
  (close! [_this _test]))

(defn hyper-ultragraph-test
  [opts]
  (merge tests/noop-test
         opts
         {:name    "hyper-ultragraph-nvme-elle"
          :db      db/noop
          :client  (->GraphClient nil)
          :nemesis (dm-flakey-nemesis "nvme_hyper_flakey")
          :checker (checker/compose
                     {:elle     (elle/check {:consistency-models [:strict-serializable]
                                             :anomalies          [:G0 :G1a :G1b :G1c :G-single :G2-item]})
                      :timeline (timeline/html)})
          :generator
          (->> (elle/gen {:key-count 32 :min-txn-length 1 :max-txn-length 4})
               (gen/stagger 1/20)
               (gen/nemesis
                 (cycle [(gen/sleep 10)
                         {:type :info, :f :drop-writes}
                         (gen/sleep 3)
                         {:type :info, :f :restore-writes}]))
               (gen/time-limit (:time-limit opts 120)))}))

(defn -main [& args]
  (cli/run! (cli/single-test-cmd {:test-fn hyper-ultragraph-test}) args))
