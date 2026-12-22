(defproject jepsen.hyper-ultragraph "0.1.0"
  :description "Jepsen outside-in fault-injection harness for nx-ultragraph hyper-scale engine"
  :license {:name "Apache-2.0"}
  :main jepsen.hyper-ultragraph
  :dependencies [[org.clojure/clojure "1.12.0"]
                 [jepsen "0.3.8"]
                 [elle "0.2.3"]
                 [knossos "0.3.12"]])
